import random
import os
import json
from glob import glob


ROOT_PATH = '/mnt/ssd/face_attributes/face_expressions'
EXPRESSIONS = ['anger', 'disgust', 'fear', 'contempt', 'happiness', 'sadness', 'surprise', 'neutral']
class_idx_mapping = {
    'anger': 0, 'disgust': 1, 'fear': 2, 'happiness': 3, 'sadness': 4, 'surprise': 5, 'neutral': 6
}
SUFFIXES = ('jpg', 'png', 'bmp', 'tiff', 'jpeg', 'tif')
ORIGIN_TRAIN_FILE = '/mnt/ssd/face_attributes/train.json'
ORIGIN_VALID_FILE = '/mnt/ssd/face_attributes/valid.json'
NEW_TRAIN_FILE = '/home/wangshiguang/train_new.json'
NEW_VALID_FILE = '/home/wangshiguang/valid_new.json'

def list_folders(path, folders=None):
    if folders is None:
        folders = []
    # 获取路径下的所有文件和文件夹
    entries = os.listdir(path)

    # 过滤出文件夹
    sub_folders = [entry for entry in entries if os.path.isdir(os.path.join(path, entry))]

    # 输出文件夹列表
    # print("Folders in '{}':".format(path))
    for folder in sub_folders:
        # print(os.path.join(path, folder))
        sub_folder = os.path.join(path, folder)
        folders.append(sub_folder)
        # 递归调用，列出子文件夹
        list_folders(sub_folder, folders)

train_samples = []  # 694379 imgs
valid_samples = []  # 27550 imgs
datasets = os.listdir(ROOT_PATH)
for dataset in datasets:
    if dataset == 'zipfile':
        continue
    folders = []
    list_folders(os.path.join(ROOT_PATH, dataset), folders)
    train_folders = [f for f in folders if 'train/' in f]
    val_folders = [f for f in folders if 'val/' in f or 'valid/' in f]
    # import pdb; pdb.set_trace()
    # print(train_folders)
    if len(train_folders) > 7:
        train_folders = [f for f in train_folders if 'aligned_112/' in f and 'Contempt' not in f and 'contempt' not in f]
    assert len(train_folders) == 7, f'{len(train_folders)}: {train_folders}'
    if len(val_folders) != 0:
        if len(val_folders) > 7:
            val_folders = [f for f in val_folders if 'aligned_112/' in f and 'Contempt' not in f and 'contempt' not in f]
        assert len(val_folders) == 7, f'{len(val_folders)}: {val_folders}'
    for expression_folder in train_folders:
        expression = expression_folder.split('/')[-1].lower()
        assert expression in EXPRESSIONS, f'Unexpected expression: {expression_folder}'
        images = []
        for f in os.listdir(expression_folder):
            f = os.path.join(expression_folder, f)
            if f.split('.')[-1].lower() not in SUFFIXES:
                print(f'Missed file: {f}')
            images.append(f)
            sample = {
                "img_path": f.replace(ROOT_PATH, 'face_expressions'),
                "gt_label": {"face_expression": class_idx_mapping[expression]}
            }
            train_samples.append(sample)
        print(expression_folder, len(images))

    for expression_folder in val_folders:
        expression = expression_folder.split('/')[-1].lower()
        assert expression in EXPRESSIONS, f'Unexpected expression: {expression_folder}'
        images = []
        for f in os.listdir(expression_folder):
            f = os.path.join(expression_folder, f)
            if f.split('.')[-1].lower() not in SUFFIXES:
                print(f'Missed file: {f}')
            images.append(f)
            sample = {
                "img_path": f.replace(ROOT_PATH, 'face_expressions'),
                "gt_label": {"face_expression": class_idx_mapping[expression]}
            }
            valid_samples.append(sample)
        print(expression_folder, len(images))


# 5. filter unblanced samples, `happiness`(3), `neutral`(6)
keep_k = 50000
happiness_samples = []
neutral_samples = []
for idx, sample in enumerate(train_samples):
    label = sample['gt_label']['face_expression']
    if label == 3:
        happiness_samples.append(idx)
    elif label == 6:
        neutral_samples.append(idx)

other_samples = set(range(len(train_samples))) - set(happiness_samples) - set(neutral_samples)
happiness_samples = random.sample(happiness_samples, keep_k)
neutral_samples = random.sample(neutral_samples, keep_k)
remain_samples = set(list(other_samples) + happiness_samples + neutral_samples)
_train_samples = []
for idx, sample in enumerate(train_samples):
    if idx in remain_samples:
        _train_samples.append(sample)
train_samples = _train_samples

# # 1. face_expression
# new_train_samples = json.load(open(ORIGIN_TRAIN_FILE, "r")) # 694379 imgs 
# new_train_samples['metainfo']['tasks']=["face_expression"]
# new_train_samples['data_list']=train_samples
# json.dump(new_train_samples, open(NEW_TRAIN_FILE, "w+")) # 27550 imgs

# new_valid_samples = json.load(open(ORIGIN_VALID_FILE, "r")) # 57969 imgs
# new_valid_samples['metainfo']['tasks']=["face_expression"]
# new_valid_samples['data_list']=valid_samples # 85519 imgs
# json.dump(new_valid_samples, open(NEW_VALID_FILE, "w+"))

# # 2. train_new
# new_train_samples = json.load(open(ORIGIN_TRAIN_FILE, "r")) # 752520 imgs 
# new_train_samples['metainfo']['tasks'].append("face_expression")
# new_train_samples['data_list'].extend(train_samples)
# json.dump(new_train_samples, open(NEW_TRAIN_FILE, "w+")) # 1446899 imgs

# new_valid_samples = json.load(open(ORIGIN_VALID_FILE, "r")) # 57969 imgs
# new_valid_samples['metainfo']['tasks'].append("face_expression")
# new_valid_samples['data_list'].extend(valid_samples) # 85519 imgs
# json.dump(new_valid_samples, open(NEW_VALID_FILE, "w+"))

# # 3. filter `happiness` and translate it into `smile`
# new_valid_samples = json.load(open(ORIGIN_VALID_FILE, "r"))
# smile_valid_samples = []
# for sample in valid_samples:
#     if sample['gt_label']['face_expression'] == 3:
#         sample['gt_label'] = {'smile': 1}
#     else:
#         sample['gt_label'] = {'smile': 0}
#     smile_valid_samples.append(sample)
# new_valid_samples['metainfo']['tasks'] = ["smile"]

# new_valid_samples['data_list'] = smile_valid_samples
# json.dump(new_valid_samples, open(NEW_VALID_FILE, "w+"))

# 4. face_expression distribution analisys
expression_samples = {}
for sample in train_samples:
    label = sample['gt_label']['face_expression']
    if label in expression_samples:
        expression_samples[label] += 1
    else:
        expression_samples[label] = 1
print(expression_samples)
