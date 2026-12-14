import os

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from get_data import get_new_input_data

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def pad_to_len(list_data, max_len, pad_value):
    list_data = list_data[-max_len:]
    len_to_pad = max_len - len(list_data)
    pads = [pad_value] * len_to_pad
    list_data.extend(pads)
    return list_data


def label_padding(label_list, max_len, value=-1):
    padded_label = []
    for sublist in label_list:
        padded_sublist = sublist + [value] * (max_len - len(sublist))
        padded_label.append(padded_sublist)
    return padded_label


class DailyDialogRobertaDataset(Dataset):
    def __init__(self, split, tokenizer):
        self.max_len = 512
        self.pad_value = 1
        self.tokenizer = tokenizer
        self.data, self.labels, self.emotions, self.speakers = self.read(split, tokenizer)
        assert len(self.data) == len(self.labels)

    def read(self, split, tokenizer):
        dialogs = get_new_input_data(split)
        data_list = []
        label_list = []
        emotion_list = []
        speaker_list = []
        for turn_data in tqdm(dialogs):
            speakers = turn_data["speaker"]
            cause_labels = turn_data["cause"]
            context = turn_data["text"]
            emo_label = turn_data["emo_label"]
            emos = turn_data["emotion"]

            # Emotion-rich prompt (paper Eq.1): "<s> John happily says: ... </s>"
            text = []
            for speaker, con, emo in zip(speakers, context, emos):
                text.append(tokenizer.cls_token + ' ' + speaker + " " + emo + " " + "says: " + con + tokenizer.sep_token)
            text = ''.join(text)
            token_ids = tokenizer(text)['input_ids'][1:-1]

            if len(token_ids) > 510:
                # Keep the last 510 tokens; labels/emotions keep only the
                # utterances whose CLS token survived the truncation.
                token_ids = token_ids[-510:]
                cls_position = token_ids.index(0)
                n_utterance = token_ids[cls_position:].count(0)
                emo_label = emo_label[-n_utterance:]
                cause_labels = cause_labels[-n_utterance:]
                speakers = speakers[-n_utterance:]
            data_list.append(token_ids)
            label_list.append(cause_labels)
            emotion_list.append(emo_label)
            speaker_list.append(speakers)
        return data_list, label_list, emotion_list, speaker_list

    def __getitem__(self, index):
        return self.data[index], self.labels[index], self.emotions[index]

    def __len__(self):
        return len(self.data)


def collate_fn(data):
    token_ids = []
    labels = []
    emotions = []
    for d in data:
        token_ids.append(pad_to_len(d[0], 512, 1))
        labels.append(d[1])
        emotions.append(pad_to_len(d[2], 512, 7))

    labels = label_padding(labels, 512, -1)
    token_ids = torch.LongTensor(token_ids)
    labels = torch.LongTensor(labels)
    emotions = torch.LongTensor(emotions)
    label_mask = (labels != -1).long()
    emo_mask = (emotions != 7).long()
    return token_ids, labels, label_mask, emotions, emo_mask
