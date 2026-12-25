"""Run from the project folder. Requires the same packages as appp.py."""
import argparse, csv, hashlib, os, secrets, tempfile
from pathlib import Path, PureWindowsPath
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset' / 'lfw_subset'

def read_split(split):
    rows = []
    for line in (ROOT / (split + '_images.txt')).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        p = PureWindowsPath(line.strip())
        if p.parent.parent.name != 'lfw_subset' or '..' in p.parts:
            raise ValueError('Unexpected dataset path: ' + line)
        rows.append((split, p.parent.name, DATA / p.parent.name / p.name))
    if not rows:
        raise ValueError('Empty ' + split + ' list')
    return rows

def manifest():
    rows = read_split('test') + read_split('train')
    if len({p for _,_,p in rows}) != len(rows):
        raise ValueError('Duplicate paths or train/test overlap. Check the split files.')
    labels = sorted({name for _,name,_ in rows})
    return labels, rows

def choose(scores, labels, cutoff):
    first, second = scores.topk(2).values.tolist()
    name = labels[int(scores.argmax().item())]
    good = first >= cutoff and first - second >= 0.15
    return name, first, good

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', choices=['root','models'])
    parser.add_argument('--threshold', type=float, default=0.90)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('Threshold must be between 0 and 1')
    os.chdir(ROOT)
    labels, rows = manifest()
    print(len(labels), 'classes,', len(rows), 'listed images')
    current = {p.name for p in DATA.iterdir() if p.is_dir()}
    if current != set(labels):
        print('Folder differences:', sorted(current.symmetric_difference(labels)))
        print('Using the sorted labels from the saved splits.')
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.models import resnet50
    transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    paths = {'root': ROOT/'resnet_lfw.pth', 'models': ROOT/'models'/'resnet_lfw.pth'}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    def load(path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        net = resnet50(weights=None, num_classes=len(labels))
        net.load_state_dict(state, strict=True)
        return net.to(device).eval()
    @torch.inference_mode()
    def infer(net, batch):
        return net(torch.stack(batch).to(device)).softmax(dim=1).cpu()

    if args.demo:
        import appp as web
        from flask import session, request, jsonify
        if not hasattr(web, 'UNLEARNING_FILE') or not hasattr(web, 'predict_person'):
            raise RuntimeError('Expected the two-list version of appp.py with UNLEARNING_FILE. Stopping safely.')
        net = load(paths[args.demo])
        class Uncertain(Exception):
            pass
        def predict(image):
            scores = infer(net, [transform(image.convert('RGB'))])[0]
            name, prob, ok = choose(scores, labels, args.threshold)
            if not ok:
                raise Uncertain()
            return name, prob * 100
        @web.app.before_request
        def check_upload():
            if request.path not in ('/recognize','/verify-forgetting') or request.method != 'POST':
                return
            if request.path == '/recognize':
                session.clear()
            if 'image' not in request.files:
                return
            from flask import g
            f = request.files['image']
            try:
                from io import BytesIO
                with Image.open(BytesIO(f.read())) as im:
                    g.face_result = predict(im)
            except Uncertain:
                return jsonify(success=False, forgotten=False, message='Uncertain match. Try another clear photo. This is not evidence of forgetting.')
            except (OSError, ValueError):
                return jsonify(success=False, message='Cannot read image.')
            finally:
                f.stream.seek(0)
        def cached_predict(image):
            from flask import g
            return g.face_result if hasattr(g,'face_result') else predict(image)
        web.predict_person = cached_predict
        web.model, web.CLASS_NAMES, web.transform = net, labels, transform
        web.app.secret_key = secrets.token_hex(32)
        with tempfile.TemporaryDirectory() as tmp:
            web.UNLEARNING_FILE = Path(tmp)/'unlearning_status.json'
            print('DEMO ONLY. Active model:', paths[args.demo], 'Temporary status file:', web.UNLEARNING_FILE)
            web.app.run(host='127.0.0.1',port=5000,debug=False,use_reloader=False)
        return

    out = ROOT / datetime.now().strftime('face_audit_%Y%m%d_%H%M%S')
    out.mkdir()
    print('Reports:',out)
    seen = {}
    for key,path in paths.items():
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                print(key,'is identical to',seen[digest], 'so use the same results.')
                continue
            net = load(path)
            seen[digest] = key
        except Exception as exc:
            print('Could not load',path,exc)
            continue
        print('Checking',key,path,flush=True)
        with (out/(key+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['split','image','expected','raw_prediction','top_score','decision'])
            for split in ('test','train'):
                subset = [r for r in rows if r[0]==split]
                total = correct = wrong = rejected = 0
                for i in range(0,len(subset),16):
                    batch, items = [], []
                    for _,expected,p in subset[i:i+16]:
                        try:
                            with Image.open(p) as im:
                                batch.append(transform(im.convert('RGB')))
                            items.append((expected,p))
                        except (OSError,ValueError) as exc:
                            w.writerow([split,p.name,expected,'','','unreadable '+str(exc)])
                    if not batch:
                        continue
                    for (expected,p), scores in zip(items,infer(net,batch)):
                        name, prob, ok = choose(scores,labels,args.threshold)
                        result = 'uncertain' if not ok else ('correct' if name==expected else 'wrong')
                        total += 1
                        correct += int(name==expected)
                        wrong += int(result=='wrong')
                        rejected += int(not ok)
                        w.writerow([split,p.name,expected,name,round(prob,6),result])
                        if p.name.lower()=='alvaro_uribe_0009.jpg':
                            print(key,p.name,name,round(prob,4),result)
                    if i % 160 == 0:
                        print(split,total,'/',len(subset),flush=True)
                print(key,split,'raw correct',correct,'/',total,'accepted wrong',wrong,
                      'uncertain',rejected,'unreadable',len(subset)-total,flush=True)
        del net
    if not seen:
        raise RuntimeError('No compatible checkpoint loaded. Check paths and PyTorch version.')
if __name__ == '__main__':
    main()
