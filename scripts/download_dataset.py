from pathlib import Path
import concurrent.futures as cf
import hashlib,json,os,threading,time,urllib.request,gzip

PIN='4b73468fc5b0f1950f9f66fada70ad3a4f9327cb'
BASE=f'https://raw.githubusercontent.com/hudl/open-data/{PIN}/'
PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'data/raw/football_pressing_study'
OUT = PROJECT / 'outputs/football_dataset_audit_20261119'
LOCAL=threading.local()
ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
def get_bytes(rel):
 req=urllib.request.Request(urllib.request.quote(BASE+rel,safe=':/%'),headers={'User-Agent':'FootballResearchDatasetAudit/1.0','Accept-Encoding':'gzip'})
 with urllib.request.urlopen(req,timeout=55) as response:
  b=response.read()
  return gzip.decompress(b) if response.headers.get('Content-Encoding')=='gzip' else b
def fetch(rel):
 target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
 for attempt in range(5):
  try:
   cached=target.exists()
   b=target.read_bytes() if cached else get_bytes(rel)
   if rel.endswith('.json'):json.loads(b)
   if not cached:
    part=target.with_suffix(target.suffix+'.part');part.write_bytes(b);os.replace(part,target)
   return {'path':rel,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'cached':cached,'ok':True}
  except Exception as e:
   if attempt==4:return {'path':rel,'ok':False,'error':str(e)}
   time.sleep(min(2**attempt,12))

if __name__=='__main__':
 start=time.time();records=[]
 for rel in ['README.md','LICENSE.pdf','data/competitions.json','doc/StatsBomb Open Data Specification v1.1.pdf']:
  rec=fetch(rel);records.append(rec);print('source',rel,rec['ok'],flush=True)
 leagues={2:'Premier League',11:'La Liga',12:'Serie A',7:'Ligue 1'};matches=[]
 for cid,name in leagues.items():
  rel=f'data/matches/{cid}/27.json';rec=fetch(rel);records.append(rec)
  if not rec['ok']:raise RuntimeError(rec)
  rows=json.loads((ROOT/rel).read_bytes())
  for row in rows:row['_league']=name;row['_cid']=cid
  matches+=rows;print('league',name,len(rows),flush=True)
 (OUT/'matches.json').write_text(json.dumps(matches),encoding='utf-8')
 targets=[f'data/events/{m["match_id"]}.json' for m in matches]+[f'data/lineups/{m["match_id"]}.json' for m in matches]
 total=len(targets);done=0;last=0
 with (OUT/'download_progress.jsonl').open('a',encoding='utf-8') as log,cf.ThreadPoolExecutor(max_workers=6) as ex:
  for rec in ex.map(fetch,targets):
   records.append(rec);log.write(json.dumps(rec)+'\n');log.flush();done+=1
   if done%50==0 or time.time()-last>20:
    state={'complete_files':done,'total_files':total,'elapsed_seconds':round(time.time()-start),'failed_so_far':sum(not r['ok'] for r in records)}
    (OUT/'download_status.json').write_text(json.dumps(state));print(json.dumps(state),flush=True);last=time.time()
 result={'repository':'https://github.com/hudl/open-data','commit':PIN,'download_date':time.strftime('%Y-%m-%d'),'matches':len(matches),'files':records,'elapsed_seconds':round(time.time()-start)}
 (OUT/'download_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('COMPLETE',len(matches),'matches',sum(not x['ok'] for x in records),'failed files','seconds',round(time.time()-start),flush=True)

 if any(not rec['ok'] for rec in records): raise RuntimeError('Incomplete source files. Rerun to retry missing downloads.')
