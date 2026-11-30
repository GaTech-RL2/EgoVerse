"""11-02 (user: round-3 cart policy, "let's also predict the future dino feature"): per-row DINOv3-B/16 world-model targets for the
round-3 raise-cut rows, = ../sim_gr1_pour/ptfwam_1102/make_dino_wm_pour.py's contract (timm vit_base_patch16_dinov3.lvd1689m, fp16,
patch tokens adaptive-avg-pooled to 4 x 4, per-token LayerNorm, 16 x 768 = 12,288 float32 per row; the training reads it 1.0 s ahead),
on the human Aria RGB of release cart_chuye_1102 r2 (obs.aria_image 224, the frames the clouds are built from). Writes one
dino_<ep>.npy per episode (rows = the r2 episode's rows); assemble.py adds them as obs.dino_wm.
usage: python make_dino_wm_cart.py RGB_RELEASE OUT_DIR"""
import io, sys, h5py
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image

GRID, FEAT = 4, 768


def main():
    rgb, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    import timm
    dev = 'cuda'; net = timm.create_model('vit_base_patch16_dinov3', pretrained=True, num_classes=0, img_size=224).to(dev).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    h5 = h5py.File(rgb, 'r'); files = sorted(h5['data']); print(len(files), 'episodes', flush=True)
    for fp in files:
        ep = int(fp.split('_')[1]); dst = out / f'dino_{ep:06d}.npy'
        if dst.exists():
            continue
        imgs = h5['data'][fp]['obs/aria_image']
        res = np.empty((len(imgs), GRID * GRID * FEAT), np.float32)
        with torch.inference_mode():
            for lo in range(0, len(imgs), 128):
                batch = np.asarray(imgs[lo:lo + 128])
                assert batch.shape[1:] == (224, 224, 3), batch.shape
                x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(dev).float() / 255.0; x = ((x - mean) / std).half()
                f = net.forward_features(x)[:, net.num_prefix_tokens:].float(); B = f.shape[0]
                f = torch.nn.functional.adaptive_avg_pool2d(f.reshape(B, 14, 14, FEAT).permute(0, 3, 1, 2), GRID)
                f = torch.nn.functional.layer_norm(f.permute(0, 2, 3, 1).reshape(B, GRID * GRID, FEAT), (FEAT,))
                res[lo:lo + B] = f.reshape(B, -1).cpu().numpy()
        assert np.isfinite(res).all(), ep
        np.save(out / f'.dino_{ep:06d}.tmp.npy', res); (out / f'.dino_{ep:06d}.tmp.npy').rename(dst)
        if ep % 20 == 0:
            print(f'ep {ep}: {len(imgs)} rows', flush=True)
    print('DINO_WM_CART_DONE', out, flush=True)


if __name__ == '__main__':
    main()
