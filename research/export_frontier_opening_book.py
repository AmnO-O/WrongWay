"""Embed or replace a Frontier opening book in a standalone MCTS agent."""
import argparse,base64,json,py_compile,re,zlib
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--book',required=True);ap.add_argument('--base',default='submissions/trong_mcts_v1.py');ap.add_argument('--out',default='submissions/trong_mcts_frontier_book.py');a=ap.parse_args();p=json.loads(Path(a.book).read_text(encoding='utf-8'));mapping={k:v['action'] for k,v in p['entries'].items()};blob=base64.b85encode(zlib.compress(json.dumps(mapping,separators=(',',':')).encode(),9)).decode()
    src=Path(a.base).read_text(encoding='utf-8')
    anchor='EVAL_W=(-27.528,94.729,85.834,47.713,280.907,73.887,-49.586,-6.522,-6.893,76.755,-11.768,35.182,-4.986,4.237,-44.217,71.311)'
    block=f'''\n_BOOK=json.loads(zlib.decompress(base64.b85decode({blob!r})).decode())\ndef _book_key(st,goals):return ",".join(str(x) for x in (*st,*goals))\n'''
    existing=r'_BOOK=json\.loads\(zlib\.decompress\(base64\.b85decode\([^\r\n]+\)\.decode\(\)\)'
    if re.search(existing,src):
        src=re.sub(existing,block.strip().splitlines()[0],src,count=1)
        replaced=True
    else:
        src=src.replace('import random','import random\nimport base64\nimport zlib\nimport json',1)
        src=src.replace(anchor,anchor+block,1)
        replaced=False
    target='''        if st[3]==0:\n            action=race_action(st,0,goals,obs.get('max_turns',500)-turn)'''
    inject='''        book_action=_BOOK.get(_book_key(st,goals))\n        if book_action is not None and (book_action in legal if book_action<81 else (allowed is not None and book_action-81 in allowed)):\n            _MCTS_RECENT.append(st[0]);LAST_INFO={'mode':'frontier_book'}\n            return action_dict(book_action)\n        if st[3]==0:\n            action=race_action(st,0,goals,obs.get('max_turns',500)-turn)'''
    if not replaced:
        if src.count(target)!=1:raise SystemExit('book injection anchor changed')
        src=src.replace(target,inject,1)
    elif src.count("book_action=_BOOK.get(_book_key(st,goals))")!=1:
        raise SystemExit('existing book lookup is missing or duplicated')
    out=Path(a.out);out.write_text(src,encoding='utf-8');py_compile.compile(str(out),doraise=True);print(f'wrote {out}: {len(mapping)} book entries, {len(blob)} encoded bytes ({"replaced" if replaced else "inserted"})')
if __name__=='__main__':main()
