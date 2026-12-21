import json
from pathlib import Path

"""SSv2 lacks a class id <-> video list dictionnary. This file builds it as a json."""


path = Path("/Data/aurelien.castillon/SSv2/labels")

with open(path/"labels.json", 'r') as f:
    label_to_id = json.loads(f.read())

n = len(label_to_id)

l = [[] for i in range(n)]

with open(path/"train.json", 'r') as f:
    train = json.loads(f.read())

for i in train:
    label = i["template"].replace('[','').replace(']','')
    label_id = int(label_to_id[label])
    l[label_id].append(int(i["id"]))

train_classes = { i:l[i] for i in range(n) } # label_id : videos id list 

with open(path/"train_classes.json", 'w') as f:
    f.write(json.dumps(train_classes))


