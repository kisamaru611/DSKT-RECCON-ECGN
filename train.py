import argparse
import contextlib
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataloader import DailyDialogRobertaDataset, collate_fn
from loss import MaskedBCELoss
from models.model import CLModel


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False, help='do not use GPU')
    parser.add_argument('--lr', type=float, default=1e-5, metavar='LR', help='learning rate')
    parser.add_argument('--bert_path', type=str, default='FacebookAI/roberta-base')
    parser.add_argument('--accumulate_step', type=int, default=1)
    parser.add_argument('--weight_decay', type=float, default=3e-4)
    parser.add_argument('--batch_size', type=int, default=8, metavar='BS', help='batch size')
    parser.add_argument('--epochs', type=int, default=40, metavar='E', help='number of epochs')
    parser.add_argument('--num_attention_heads', type=int, default=1, help='attention heads of the graph transformer')
    parser.add_argument('--save', action='store_true', default=False, help='whether to save best model')
    parser.add_argument('--model_size', default='base', help='roberta-base or large')
    parser.add_argument('--fp16', action='store_true', help='use torch.autocast mixed precision')
    parser.add_argument('--dropout', type=float, default=0.1, metavar='dropout', help='dropout rate')
    parser.add_argument('--pad_value', type=int, default=1, help='padding token id')
    parser.add_argument('--wp', type=int, default=1, help='past window size')
    parser.add_argument('--wf', type=int, default=1, help='future window size')
    parser.add_argument('--n_layers', type=int, default=1, help='num layers of GNN')
    parser.add_argument('--use_bn', action='store_true', default=False, help='batch norm after the graph transformer')
    parser.add_argument('--seeds', type=str, default='1,2,3,4',
                        help='comma-separated seeds; the paper reports mean/std over 1,2,3,4')
    return parser.parse_args()


def get_paramsgroup(model):
    """Encoder fine-tuned at lr/4; no weight decay on bias/LayerNorm."""
    no_decay = ['bias', 'LayerNorm.weight']
    bert_params = list(map(id, model.f_context_encoder.parameters()))
    params = []
    for name, param in model.named_parameters():
        params.append({
            'params': param,
            'lr': args.lr / 4 if id(param) in bert_params else args.lr,
            'weight_decay': 0 if any(nd in name for nd in no_decay) else args.weight_decay,
        })
    return params


def get_DailyDialog_loaders(tokenizer, batch_size=8, num_workers=0, pin_memory=False):
    train_loader = DataLoader(DailyDialogRobertaDataset('train', tokenizer),
                              batch_size=batch_size, num_workers=num_workers,
                              pin_memory=pin_memory, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(DailyDialogRobertaDataset('valid', tokenizer),
                              batch_size=1, num_workers=num_workers,
                              pin_memory=pin_memory, collate_fn=collate_fn)
    test_loader = DataLoader(DailyDialogRobertaDataset('test', tokenizer),
                             batch_size=1, num_workers=num_workers,
                             pin_memory=pin_memory, collate_fn=collate_fn)
    return train_loader, valid_loader, test_loader


def train_or_eval_model(model, loss_function, dataloader, device, optimizer=None, mode="train"):
    losses, preds, labels, masks = [], [], [], []
    # On test: accuracy on the utterance right before an emotion switch.
    correct_count = []

    if mode == "train":
        model.train()
    else:
        model.eval()

    for step, batch in enumerate(dataloader):
        if mode == "train":
            optimizer.zero_grad()
        input_ids, label, label_mask, emotions, emo_mask = batch
        input_ids = input_ids.to(device)
        label = label.to(device)
        label_mask = label_mask.to(device)
        emotions = emotions.to(device)
        emo_mask = emo_mask.to(device)

        autocast_ctx = torch.autocast(device_type=device) if args.fp16 else contextlib.nullcontext()
        grad_ctx = torch.no_grad() if mode != "train" else contextlib.nullcontext()
        with autocast_ctx, grad_ctx:
            log_prob, utt_mask = model(input_ids, emotions, emo_mask)

        label_mask = label_mask.eq(1)
        utt_mask = utt_mask.eq(1)
        if mode == "train":
            loss = loss_function(label, log_prob, label_mask, utt_mask, device)
            if args.accumulate_step > 1:
                loss = loss / args.accumulate_step
        else:
            loss = torch.tensor([0])

        log_prob = torch.masked_select(log_prob, utt_mask)
        labels_ = torch.masked_select(label.float(), label_mask)
        emos = torch.masked_select(emotions, utt_mask).cpu()
        pred_ = torch.gt(log_prob.view(-1), 0.5).long()

        if mode == "test" and len(emos) > 1 and emos[-1] != emos[-2]:
            error = pred_.cpu() != labels_.view(-1).cpu()
            correct_count.append(0 if error[-2] else 1)

        preds.append(pred_.cpu().numpy())
        labels.append(labels_.view(-1).cpu().numpy())
        masks.append(label_mask.view(-1).cpu().numpy())
        losses.append(loss.item() * masks[-1].sum())
        if mode == "train":
            loss.backward()
            if (step + 1) % args.accumulate_step == 0:
                optimizer.step()

    if preds == []:
        return float('nan'), float('nan'), float('nan'), [], [], [], float('nan'), []

    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    masks = np.concatenate(masks)

    avg_loss = round(np.sum(losses) / np.sum(masks), 4)
    avg_fscore = round(f1_score(labels, preds, average='macro') * 100, 2)
    if mode in ("valid", "test"):
        if mode == "test" and correct_count:
            print("correct_ratio:", sum(correct_count) / len(correct_count))
        reports = classification_report(labels, preds, target_names=['neg', 'pos'], digits=4)
        return avg_loss, [avg_fscore], reports
    return avg_loss, [avg_fscore]


if __name__ == '__main__':
    args = get_parser()
    print(args)

    args.cuda = torch.cuda.is_available() and not args.no_cuda
    device = "cuda" if args.cuda else "cpu"
    print('Running on GPU' if args.cuda else 'Running on CPU')

    n_epochs = args.epochs
    batch_size = args.batch_size

    fscore_list = []
    tokenizer = AutoTokenizer.from_pretrained(args.bert_path)
    for seed in [int(s) for s in args.seeds.split(',')]:
        seed_everything(seed)

        model = CLModel(args, tokenizer).to(device)
        print('DailyDialog RECCON Model.')

        loss_function = MaskedBCELoss()
        train_loader, valid_loader, test_loader = get_DailyDialog_loaders(
            tokenizer=tokenizer, batch_size=batch_size, num_workers=0)
        optimizer = AdamW(get_paramsgroup(model), lr=args.lr)

        valid_losses, valid_fscores = [], []
        test_losses, test_fscores = [], []
        valid_reports, test_reports = [], []

        max_valid_f1 = 0
        continue_not_increase = 0
        for e in range(n_epochs):
            increase_flag = False
            start_time = time.time()
            train_loss, train_fscore = train_or_eval_model(
                model, loss_function, train_loader, device, optimizer, mode="train")
            valid_loss, valid_fscore, valid_report = train_or_eval_model(
                model, loss_function, valid_loader, device, mode="valid")
            test_loss, test_fscore, test_report = train_or_eval_model(
                model, loss_function, test_loader, device, mode="test")
            if valid_fscore[0] > max_valid_f1:
                max_valid_f1 = valid_fscore[0]
                increase_flag = True
                if args.save:
                    os.makedirs('./save_dicts', exist_ok=True)
                    torch.save(model.state_dict(), './save_dicts/best_model_{}.pkl'.format(seed))
                    print('Best Model Saved!')
            valid_losses.append(valid_loss)
            valid_fscores.append(valid_fscore)
            valid_reports.append(valid_report)
            test_losses.append(test_loss)
            test_fscores.append(test_fscore)
            test_reports.append(test_report)

            print('epoch: {}, train_loss: {}, fscore: {}, valid_loss: {}, fscore: {}, '
                  'test_loss: {}, fscore: {}, time: {} sec'.format(
                      e + 1, train_loss, train_fscore, valid_loss, valid_fscore,
                      test_loss, test_fscore, round(time.time() - start_time, 2)))
            if increase_flag:
                continue_not_increase = 0
            else:
                continue_not_increase += 1
                if continue_not_increase >= 5:
                    print('early stop.')
                    break

        valid_fscores = np.array(valid_fscores).transpose()
        test_fscores = np.array(test_fscores).transpose()
        score_at_valid_loss = test_fscores[0][np.argmin(valid_losses)]
        score_at_valid_f1 = test_fscores[0][np.argmax(valid_fscores[0])]
        score_at_test_f1 = test_fscores[0][np.argmax(test_fscores[0])]
        print('Test Scores:')
        print('For RECCON-DD:')
        print('F1@Best Valid Loss: {}'.format([score_at_valid_loss]))
        print('F1@Best Valid F1: {}'.format([score_at_valid_f1]))
        print('F1@Best Test F1: {}'.format([score_at_test_f1]))
        fscore_list.append(score_at_valid_f1)

        print(test_reports[np.argmax(valid_fscores[0])])
        print(test_reports[np.argmax(test_fscores[0])])

    print(f'fscore: {np.round(np.mean(fscore_list), 2)}(+-{np.round(np.std(fscore_list), 2)})')
