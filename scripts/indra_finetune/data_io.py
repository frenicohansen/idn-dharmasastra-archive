"""Shards of line windows: uint8 ink maps [96, W] (255 = ink) with CTC ids and metadata. One npz per shard, ragged by offsets."""
import json, numpy as np

def write_shard(path, items):
    """items: dicts with img (uint8 [96,W]), ids (list[int]), meta (dict)."""
    offs = np.cumsum([0] + [it['img'].shape[1] for it in items])
    ioffs = np.cumsum([0] + [len(it['ids']) for it in items])
    np.savez_compressed(path, img=np.concatenate([it['img'] for it in items], axis=1), offs=offs,
                        ids=np.array([i for it in items for i in it['ids']], dtype=np.int16), ioffs=ioffs,
                        meta=np.frombuffer(json.dumps([it['meta'] for it in items], ensure_ascii=False).encode(), dtype=np.uint8))

def read_shard(path):
    z = np.load(path); meta = json.loads(bytes(z['meta']).decode())
    img, offs, ids, ioffs = z['img'], z['offs'], z['ids'], z['ioffs']       # each array is decompressed once
    return [dict(img=img[:, offs[i]:offs[i + 1]], ids=ids[ioffs[i]:ioffs[i + 1]].astype(np.int64).tolist(), meta=meta[i])
            for i in range(len(meta))]
