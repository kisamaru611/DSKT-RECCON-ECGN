import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import RGCNConv, TransformerConv
from torch_geometric.utils import dense_to_sparse, to_undirected
from transformers import AutoModel

# Heterogeneous edge types: explicit (semantic) window edges, implicit
# (emotional contagion) window edges, and semantic<->emotion cross edges.
EDGE_EMO, EDGE_SEM, EDGE_CROSS = 0, 1, 2


class CLModel(nn.Module):
    def __init__(self, args, tokenizer=None):
        super().__init__()
        self.args = args
        self.pad_value = args.pad_value
        self.mask_value = 0
        self.f_context_encoder = AutoModel.from_pretrained(args.bert_path)
        self.dim = 768 if args.model_size == 'base' else 1024

        self.convs = nn.ModuleList()
        self.relus = nn.ModuleList()
        for _ in range(args.n_layers - 1):
            self.convs.append(RGCNConv(self.dim, self.dim, num_relations=3))
            self.relus.append(nn.ReLU())
        self.convs.append(RGCNConv(self.dim, self.dim // 2, num_relations=3))
        self.relus.append(nn.ReLU())

        # Per utterance: [semantic node ; emotion node] -> with the same pair
        # of the target utterance -> cause probability.
        g_dim = self.dim // 2 * args.num_attention_heads * 2
        self.mlp = nn.Sequential(nn.Linear(2 * g_dim, self.dim), nn.ReLU(), nn.Dropout(args.dropout),
                                 nn.Linear(self.dim, 1))
        # Pre-computed RoBERTa embeddings of the 7 emotion adverbs + 1 padding row (emo_emb.py).
        emo_embedding = torch.load("./emo_embeddings/emotion_embeddings.pt")
        self.emotion_embedding = nn.Embedding.from_pretrained(emo_embedding, freeze=False)
        self.tokenizer = tokenizer

        self.transformer = TransformerConv(self.dim // 2, self.dim // 2, heads=self.args.num_attention_heads)
        self.bn = nn.BatchNorm1d(self.dim // 2 * args.num_attention_heads)

        self.pi = torch.acos(torch.zeros(1)).item()

    def device(self):
        return self.f_context_encoder.device

    def forward(self, sentences, emotions, emo_mask):
        """Predict, for each utterance, whether it causes the target emotion.

        Returns per-utterance cause probabilities padded to length 512 with -1,
        plus the corresponding validity mask.
        """
        mask = 1 - (sentences == self.pad_value).long()
        utterance_encoded = self.f_context_encoder(
            input_ids=sentences, attention_mask=mask, return_dict=True
        )['last_hidden_state']
        # One semantic node per utterance: the hidden state at its CLS token.
        cls_pos = (sentences == self.mask_value)

        emotion_encoded = self.emotion_embedding(emotions)

        graph, graph_list = self.batch_graphify(utterance_encoded, cls_pos, emotion_encoded, emo_mask)
        x = graph.x
        edge_index = graph.edge_index
        for conv, relu in zip(self.convs, self.relus):
            x = relu(conv(x=x, edge_index=edge_index, edge_type=graph.edge_attr))
        outputs = self.transformer(x=x, edge_index=edge_index)
        if self.args.use_bn:
            outputs = self.bn(outputs)

        outputs = torch.split(outputs, [data.num_nodes for data in graph_list])
        features = []
        for feature in outputs:
            # First half of the nodes are semantic, second half emotional.
            sent_len = feature.shape[0] // 2
            g_feature = torch.cat([feature[:sent_len, :], feature[sent_len:, :]], dim=-1)
            feature_target = g_feature[-1, :].unsqueeze(0).repeat(sent_len, 1)
            g_feature = torch.cat([g_feature, feature_target], dim=-1)
            g_feature = torch.sigmoid(self.mlp(g_feature))
            f = torch.zeros(512, 1, device=g_feature.device) - 1
            f[:len(g_feature)] = g_feature
            features.append(f.permute(1, 0))
        features = torch.cat(features, dim=0)
        mask_pos = (features != -1).long()
        return features, mask_pos

    def _window_edges(self, node_features, slen):
        """Window-connected edges weighted by angular similarity of the nodes."""
        adj = torch.zeros(slen, slen).to(self.device())
        for i in range(slen):
            j = max(i - self.args.wp, 0)
            k = min(i + self.args.wf, slen)
            adj[i, j:k] = 1
            x = node_features[i, :].unsqueeze(0).repeat(k - j, 1)
            sim = F.cosine_similarity(x, node_features[j:k, :], dim=-1)
            adj[i, j:k] -= torch.acos(sim) / self.pi
        edge_index, edge_weight = dense_to_sparse(adj)
        edge_index, edge_weight = to_undirected(edge_index, edge_weight)
        return edge_index.to(self.device()), edge_weight.to(self.device())

    def batch_graphify(self, sem_sentences, sem_mask, emo_sentences, emo_mask):
        """One heterogeneous graph per conversation.

        Nodes 0..n-1 are the semantic (utterance) nodes, nodes n..2n-1 the
        emotion nodes. Utterances within a [wp, wf] window are connected within
        each modality (explicit/implicit contagion); each utterance's two nodes
        are linked by a cross edge.
        """
        batch_size = emo_mask.shape[0]
        slen = emo_mask.sum(dim=-1)

        data_list = []
        for t in range(batch_size):
            sem_features = sem_sentences[t][sem_mask[t]]
            emo_features = emo_sentences[t][emo_mask[t] == 1]
            n = slen[t]
            assert sem_features.shape[0] == n, \
                f"semantic/emotion node mismatch: {sem_features.shape[0]} vs {n}"

            edge_index_sem, _ = self._window_edges(sem_features, n)
            edge_index_emo, _ = self._window_edges(emo_features, n)
            edge_index_emo = edge_index_emo + n
            edge_index_crs = torch.tensor([[i, i + n] for i in range(n)]).T.to(self.device())
            edge_index_crs = to_undirected(edge_index_crs)

            edge_index = torch.cat([edge_index_sem, edge_index_emo, edge_index_crs], dim=-1)
            edge_type = torch.cat([
                torch.full((edge_index_sem.shape[-1],), EDGE_SEM),
                torch.full((edge_index_emo.shape[-1],), EDGE_EMO),
                torch.full((edge_index_crs.shape[-1],), EDGE_CROSS),
            ]).long().to(self.device())

            x = torch.cat([sem_features, emo_features], dim=0)
            data_list.append(Data(x=x, edge_index=edge_index, edge_attr=edge_type))

        return Batch.from_data_list(data_list), data_list
