import argparse,json
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--books',nargs='+',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();entries={}
    for name in a.books:
        for key,item in json.loads(Path(name).read_text(encoding='utf-8'))['entries'].items():
            old=entries.get(key)
            if old is None or (item.get('simulations',0),item.get('share',0))>=(old.get('simulations',0),old.get('share',0)):entries[key]=item
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'entries':entries},separators=(',',':')),encoding='utf-8');print(f'wrote {out}: {len(entries)} entries')
if __name__=='__main__':main()
