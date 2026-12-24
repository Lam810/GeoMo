"""Download the three GeoMo seeds and their matching statistics from Hugging Face."""
from pathlib import Path
import hashlib, json, shutil
from huggingface_hub import snapshot_download
root = Path(__file__).resolve().parents[1]
download = Path(snapshot_download('Zeteng/GeoMo', allow_patterns=['checkpoints/*/*', 'SHA256SUMS.json'], local_dir=root / '.weights'))
manifest = json.loads((download / 'SHA256SUMS.json').read_text())
for seed in range(3):
    for source, target in [(f'checkpoints/seed{seed}/model.pt', root / f'results/checkpoints/geomo_seed{seed}.pt'), (f'checkpoints/seed{seed}/stat.pt', root / f'results/normalization/seed{seed}/stat.pt')]:
        p = download / source
        if hashlib.sha256(p.read_bytes()).hexdigest() != manifest[source]['sha256']:
            raise ValueError('Checkpoint checksum mismatch: ' + source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
print('Three GeoMo seeds and matching normalization statistics downloaded and verified.')
