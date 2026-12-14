import json

from tqdm import tqdm

# RECCON emotion names (and their variants) -> the adverb whose RoBERTa
# embedding is used as the emotion node feature (see emo_emb.py).
EMOTION_TO_ADVERB = {
    'sadness': 'sadly', 'sad': 'sadly',
    'surprise': 'surprisingly', 'surprised': 'surprisingly',
    'happiness': 'happily', 'excited': 'happily', 'happy': 'happily',
    'fear': 'fearfully',
    'anger': 'angrily', 'angry': 'angrily',
    'neutral': 'neutrally',
    'disgust': 'disgustedly',
}
ADVERB_TO_LABEL = {'happily': 0, 'neutrally': 1, 'angrily': 2, 'sadly': 3,
                   'fearfully': 4, 'surprisingly': 5, 'disgustedly': 6}


def get_new_input_data(split=None):
    """Flatten RECCON-DD annotations into one sample per emotional utterance.

    Each sample contains the full conversation context up to the target turn
    plus binary cause labels for every context utterance.
    """
    ori_data = json.load(open('./data/original_annotation/dailydialog_' + split + '.json', 'r', encoding='utf-8'))

    dialogues = []
    for id, v in tqdm(ori_data.items()):
        conversation = v[0]
        for item in conversation:
            if item['emotion'] == 'neutral':
                continue
            causal_utterances = item.get('expanded emotion cause evidence', None)
            if causal_utterances is None:
                continue
            turn = item['turn']
            cause_labels = [0] * turn
            for index in causal_utterances:
                if index != 'b' and index <= turn:
                    cause_labels[index - 1] = 1

            context, speaker_list, emo, emo_label = [], [], [], []
            for i in range(turn):
                adverb = EMOTION_TO_ADVERB.get(conversation[i]['emotion'], conversation[i]['emotion'])
                emo.append(adverb)
                emo_label.append(ADVERB_TO_LABEL[adverb])
                speaker_list.append(conversation[i]['speaker'])
                context.append(conversation[i]['utterance'])

            dialogues.append({
                "id": id,
                "speaker": speaker_list,
                "cause": cause_labels,
                "emotion": emo,
                "text": context,
                "emo_label": emo_label,
            })
    return dialogues
