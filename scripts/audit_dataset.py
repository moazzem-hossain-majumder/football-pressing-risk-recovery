from pathlib import Path
from collections import Counter,defaultdict,deque
import concurrent.futures as cf
import csv,gzip,json,math,statistics,time,bisect
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'data/raw/football_pressing_study'
OUT = PROJECT / 'outputs/football_dataset_audit_20261119'
RESTARTS={'Kick Off','Corner','Free Kick','Throw-in','Throw In','Goal Kick'}
def name(d):return (d or {}).get('name','')
def sec(s):
 a=s.split(':');return float(a[0])*3600+float(a[1])*60+float(a[2])
def getteam(e):return e.get('team',{}).get('id')
def controlled(e):
 typ=name(e.get('type'))
 if getteam(e)!=e.get('possession_team',{}).get('id'):return False
 if typ=='Pass':return 'outcome' not in e.get('pass',{})
 if typ=='Carry':return e.get('duration',0)>=0.2
 if typ=='Goal Keeper':
  g=e.get('goalkeeper',{});return name(g.get('type')) in {'Collected','Smother','Claim'} and name(g.get('outcome')) not in {'Fail','Lost In Play','Lost Out'}
 return False
def stopped(e):
 typ=name(e.get('type'))
 if typ in {'Half End','Injury Stoppage','Referee Ball-Drop'}:return True
 if typ=='Foul Committed':return not e.get('foul_committed',{}).get('advantage',False)
 if typ=='Foul Won':return not e.get('foul_won',{}).get('advantage',False)
 if e.get('out') is True:return True
 if typ=='Pass' and name(e.get('pass',{}).get('outcome')) in {'Out','Pass Offside'}:return True
 if typ=='Shot' and name(e.get('shot',{}).get('outcome'))=='Goal':return True
 return False

def audit(m):
 mid=m['match_id'];p=ROOT/f'data/events/{mid}.json'
 if not p.exists():return {'match_id':mid,'league':m['_league'],'error':'missing events'},[],[]
 try:ev=json.loads(p.read_bytes())
 except Exception as ex:return {'match_id':mid,'league':m['_league'],'error':str(ex)},[],[]
 ev.sort(key=lambda x:x['index']);ids=[e['id'] for e in ev]
 stats={'match_id':mid,'league':m['_league'],'events':len(ev),'duplicate_event_ids':len(ids)-len(set(ids)), 'pressures':0,'shots':0,'missing_shot_xg':0,'bad_pressure_location':0,'pressure_missing_possession':0,'under_pressure_true':0,'counterpress_true':0,'timestamp_reversals':0,'lineups_ok':False,'anchor_candidates':0,'episodes':0,'source_mb':round(p.stat().st_size/1e6,4)}
 end={};byid={e['id']:e for e in ev};dist_flip=[];dist_same=[];teams=[m['home_team']['home_team_id'],m['away_team']['away_team_id']]
 lineup=ROOT/f'data/lineups/{mid}.json'
 if lineup.exists():
  try:
   lu=json.loads(lineup.read_bytes());stats['lineups_ok']={r['team_id'] for r in lu}==set(teams) and all(len(r.get('lineup',[]))>=11 for r in lu)
  except Exception:pass
 for e in ev:
  e['_s']=sec(e['timestamp']);e['_t']=e['_s']+(e['period']-1)*3600
  end[e['period']]=max(end.get(e['period'],0),e['_s'])
 last={}
 for e in ev:
  typ=name(e['type']);per=e['period'];s=e['_s']
  if per in last and s<last[per]-0.01:stats['timestamp_reversals']+=1
  last[per]=s;stats['under_pressure_true']+=int(e.get('under_pressure') is True);stats['counterpress_true']+=int(e.get('counterpress') is True)
  if typ=='Shot':
   stats['shots']+=1;xg=e.get('shot',{}).get('statsbomb_xg');stats['missing_shot_xg']+=int(xg is None or not isinstance(xg,(float,int)) or not 0<=xg<=1)
  if typ=='Pressure':
   stats['pressures']+=1;xy=e.get('location',[])
   stats['bad_pressure_location']+=int(len(xy)!=2 or not (0<=xy[0]<=120 and 0<=xy[1]<=80))
   stats['pressure_missing_possession']+=int('possession' not in e or not e.get('possession_team'))
   # Linked opposite-team records test coordinate orientation empirically.
   for rid in e.get('related_events',[]):
    other=byid.get(rid,{})
    if getteam(other)!=getteam(e) and name(other.get('type')) in {'Pass','Carry','Ball Receipt*'} and len(other.get('location',[]))==2 and len(xy)==2:
     x,y=other['location'];dist_flip.append(math.hypot(xy[0]-(120-x),xy[1]-(80-y)));dist_same.append(math.hypot(xy[0]-x,xy[1]-y));break
 stats['orientation_pairs']=len(dist_flip);stats['median_link_distance_flip']=statistics.median(dist_flip) if dist_flip else None;stats['median_link_distance_same']=statistics.median(dist_same) if dist_same else None
 # Do not sort a bad near-half-time 00:00 timestamp into the start of a half.
 # Quarantine large regressions, and exclude nearby anchor windows conservatively.
 highwater={};time_bad=[];working=[];small_clamps=0
 for e in ev:
  per=e['period'];s=e['_s'];prev=highwater.get(per,s)
  if s<prev-1.0:
   time_bad.append((per,prev,e['id'],name(e['type'])));continue
  if s<prev:
   e['_s']=prev;e['_t']=prev+(per-1)*3600;small_clamps+=1
  highwater[per]=max(prev,s);working.append(e)
 stats['quarantined_time_events']=len(time_bad);stats['small_timestamp_clamps']=small_clamps
 ev=working
 seen=set();skips=Counter();rows=[];passes=defaultdict(deque);pressures=defaultdict(deque);poshistory=defaultdict(list);goals=Counter();reds=defaultdict(set);last_restart={};last_loss={};last_poss_team={}
 # Whole-match pass totals are only used for PRIOR-match style features later.
 pass_totals={t:Counter() for t in teams}
 for i,e in enumerate(ev):
  typ=name(e['type']);t=e['_t'];per=e['period'];team=getteam(e);poss=e.get('possession');poss_team=e.get('possession_team',{}).get('id');xy=e.get('location',[])
  if per in last_poss_team and poss_team!=last_poss_team[per] and poss_team in teams:
   last_loss[last_poss_team[per]]=t
  if poss_team in teams:last_poss_team[per]=poss_team
  if typ=='Pass' and name(e.get('pass',{}).get('type')) in RESTARTS:last_restart[per]=t
  if typ=='Pressure' and per in {1,2}:
   key=(per,poss,team)
   if key not in seen:
    seen.add(key);stats['anchor_candidates']+=1
    reason=None
    if team not in teams or poss_team not in teams or team==poss_team:reason='ambiguous_possession'
    elif len(xy)!=2 or not (0<=xy[0]<=120 and 0<=xy[1]<=80):reason='invalid_location'
    elif any(p==per and abs(e['_s']-s)<=30 for p,s,_,_ in time_bad):reason='near_timestamp_anomaly'
    elif e['_s']+20>end[per]:reason='period_end_censor'
    elif t-last_restart.get(per,-1e9)<5:reason='within_5s_restart'
    if reason:skips[reason]+=1
    else:
     opponent=poss_team
     pq=passes[opponent];dq=pressures[team]
     while pq and pq[0]['_t']<t-300:pq.popleft()
     while dq and dq[0]['_t']<t-300:dq.popleft()
     donepasses=[z for z in pq if z['_t']+z.get('duration',0)<=t]
     history=poshistory[(per,poss)]
     recent=[z for z in history if z['_t']>=t-10 and z['_t']+z.get('duration',0)<=t and name(z['type']) in {'Pass','Carry'} and getteam(z)==opponent]
     prevpasses=[z for z in recent if name(z['type'])=='Pass']
     progress=[]
     for z in recent:
      ztyp=name(z['type']);endloc=z.get('pass' if ztyp=='Pass' else 'carry',{}).get('end_location',[])
      if len(z.get('location',[]))>=2 and len(endloc)>=2:progress.append(endloc[0]-z['location'][0])
     row={'match_id':mid,'league':m['_league'],'date':m['match_date'],'kickoff':m.get('kick_off','00:00:00'),'event_id':e['id'],'event_index':e['index'],'period':per,'second':e['_s'],'pressing_team':team,'opponent':opponent,'x':xy[0],'touchline_distance':min(xy[1],80-xy[1]),'minute':e['minute'],'score_difference':goals[team]-goals[opponent],'player_difference':len(reds[opponent])-len(reds[team]),'home':int(team==teams[0]),'counterpress':int(e.get('counterpress',False)),'recent_pressure_count':len(dq),'recent_opponent_passes':len(donepasses),'recent_pressure_rate':100*len(dq)/(len(donepasses)+5),'recent_advanced_share':sum(z['location'][0]>60 for z in dq if len(z.get('location',[]))==2)/max(1,len(dq)),'recent_pressing_players':len({z.get('player',{}).get('id') for z in dq}),'possession_age':t-history[0]['_t'] if history else 0,'possession_prior_actions':len(history),'prior_pass_length':sum(z.get('pass',{}).get('length',0) for z in prevpasses)/max(1,len(prevpasses)),'prior_backward_share':sum(abs(z.get('pass',{}).get('angle',0))>math.pi/2 for z in prevpasses)/max(1,len(prevpasses)),'prior_progression':sum(progress),'time_since_loss':min(300,t-last_loss.get(team,t-300)),'recovery_3':0,'recovery_5':0,'recovery_8':0,'danger_10':0,'danger_20':0,'danger_30':0,'territory_10':0,'xg_for_20':0.0,'xg_against_20':0.0,'effective_followup_s':20.0}
     for z in ev[i+1:]:
      if z['period']!=per:break
      dt=z['_s']-e['_s']
      if dt<0:continue
      if dt>30:break
      zteam=getteam(z);ztyp=name(z['type'])
      if controlled(z) and zteam==team:
       for w in [3,5,8]:
        if dt<=w:row[f'recovery_{w}']=1
      if ztyp=='Shot':
       if zteam==opponent:
        for w in [10,20,30]:
         if dt<=w:row[f'danger_{w}']=1
       if dt<=20:
        key_xg='xg_for_20' if zteam==team else 'xg_against_20'
        row[key_xg]+=z.get('shot',{}).get('statsbomb_xg',0)
      if dt<=10 and zteam==opponent and len(z.get('location',[]))==2 and z['location'][0]>=80:row['territory_10']=1
      if stopped(z):row['effective_followup_s']=min(20.0,dt);break
     if e['_s']+30>end[per]:row['danger_30']=None
     row['net_xg_20']=row['xg_for_20']-row['xg_against_20'];rows.append(row)
  if typ=='Pressure' and team in teams:pressures[team].append(e)
  if typ=='Pass' and team in teams:
   passes[team].append(e);q=pass_totals[team];pa=e.get('pass',{});q['attempts']+=1;q['length_sum']+=pa.get('length',0);q['long']+=pa.get('length',0)>=30;q['forward']+=abs(pa.get('angle',0))<math.pi/2;q['backward']+=abs(pa.get('angle',0))>math.pi/2
   q['under_pressure_attempts']+=bool(e.get('under_pressure'));q['under_pressure_complete']+=bool(e.get('under_pressure')) and 'outcome' not in pa
  if typ=='Shot' and name(e.get('shot',{}).get('outcome'))=='Goal':goals[team]+=1
  if typ=='Own Goal Against' and team in teams:goals[next(x for x in teams if x!=team)]+=1
  card=name(e.get('foul_committed',{}).get('card')) or name(e.get('bad_behaviour',{}).get('card'))
  if card in {'Red Card','Second Yellow'}:reds[team].add(e.get('player',{}).get('id'))
  poshistory[(per,poss)].append(e)
 stats['score_reconstructed_home']=goals[teams[0]];stats['score_reconstructed_away']=goals[teams[1]];stats['score_matches_metadata']=goals[teams[0]]==m['home_score'] and goals[teams[1]]==m['away_score']
 stats['episodes']=len(rows);stats.update({'excluded_'+k:v for k,v in skips.items()});stats['recoveries_5']=sum(r['recovery_5'] for r in rows);stats['danger_20']=sum(r['danger_20'] for r in rows)
 teamstats=[{'match_id':mid,'team':t,'date':m['match_date'],'kickoff':m.get('kick_off',''),'league':m['_league'],**dict(q)} for t,q in pass_totals.items()]
 return stats,rows,teamstats

if __name__=='__main__':
 start=time.time();matches=json.loads((OUT/'matches.json').read_text());stats=[];rows=[];teamstats=[]
 with cf.ThreadPoolExecutor(max_workers=4) as ex:
  for i,(s,r,ts) in enumerate(ex.map(audit,matches),1):
   stats.append(s);rows.extend(r);teamstats.extend(ts)
   if i%100==0:print('Audited',i,'of',len(matches),'episodes',len(rows),'seconds',round(time.time()-start),flush=True)
 df=pd.DataFrame(rows);sm=pd.DataFrame(stats);sm.to_csv(OUT/'match_audit.csv',index=False)
 td=pd.DataFrame(teamstats).sort_values(['date','kickoff','match_id']);styles={};hist=defaultdict(lambda:deque(maxlen=5))
 for r in td.to_dict('records'):
  prev=list(hist[r['team']]);summ=Counter()
  for z in prev:
   for k in ['attempts','length_sum','long','forward','backward','under_pressure_attempts','under_pressure_complete']:summ[k]+=z.get(k,0)
  count=summ['attempts'];up=summ['under_pressure_attempts']
  styles[(r['match_id'],r['team'])]={'style_history_matches':len(prev),'style_passes':count,'style_long_share':summ['long']/count if count else None,'style_mean_length':summ['length_sum']/count if count else None,'style_forward_share':summ['forward']/count if count else None,'style_backward_share':summ['backward']/count if count else None,'style_under_pressure_completion':summ['under_pressure_complete']/up if up else None}
  hist[r['team']].append(r)
 for field in next(iter(styles.values())):df[field]=[styles.get((int(m),int(t)),{}).get(field) for m,t in zip(df.match_id,df.opponent)]
 df['height_directness']=df.x*df.style_long_share;df['activity_directness']=df.recent_pressure_rate*df.style_long_share
 # Date ties stay together at each chronological boundary.
 splits={};split_info=[]
 for league,group in pd.DataFrame(matches).groupby('_league'):
  group=group.sort_values(['match_date','kick_off','match_id']);dates=group.match_date.tolist();cut1=dates[int(len(dates)*.6)];cut2=dates[int(len(dates)*.8)]
  for m in group.to_dict('records'):splits[m['match_id']]='train' if m['match_date']<cut1 else 'validation' if m['match_date']<cut2 else 'test'
  split_info.append({'league':league,'validation_start':cut1,'test_start':cut2,'matches':dict(Counter(splits[m] for m in group.match_id))})
 df['split']=df.match_id.map(splits);df.to_csv(OUT/'pressure_episodes.csv.gz',index=False,compression='gzip')
 td.to_csv(OUT/'team_match_pass_summaries.csv',index=False)
 coverage=sm.groupby('league').agg(matches=('match_id','count'),events=('events','sum'),pressures=('pressures','sum'),shots=('shots','sum'),episodes=('episodes','sum'),recoveries=('recoveries_5','sum'),danger=('danger_20','sum')).reset_index()
 coverage.to_csv(OUT/'league_coverage.csv',index=False)
 splitcounts=df.groupby(['league','split']).agg(episodes=('event_id','count'),matches=('match_id','nunique'),recoveries=('recovery_5','sum'),danger=('danger_20','sum')).reset_index();splitcounts.to_csv(OUT/'split_outcomes.csv',index=False)
 totals={k:int(sm[k].sum()) for k in ['events','pressures','shots','missing_shot_xg','duplicate_event_ids','bad_pressure_location','pressure_missing_possession','timestamp_reversals','quarantined_time_events','small_timestamp_clamps','anchor_candidates','episodes']}
 totals.update({'matches':len(sm),'event_errors':int(sm.get('error',pd.Series(dtype=str)).notna().sum()),'lineups_ok':int(sm.lineups_ok.sum()),'score_metadata_disagreements':int((~sm.score_matches_metadata).sum())})
 result={'audit_date':time.strftime('%Y-%m-%d'),'totals':totals,'leagues':coverage.to_dict('records'),'split_counts':splitcounts.to_dict('records'),'split_dates':split_info,'outcome_totals':{k:int(df[k].sum()) for k in ['recovery_3','recovery_5','recovery_8','danger_10','danger_20','danger_30','territory_10']},'outcome_valid_counts':{k:int(df[k].notna().sum()) for k in ['recovery_3','recovery_5','recovery_8','danger_10','danger_20','danger_30','territory_10']},'excluded_totals':{k:int(sm[k].fillna(0).sum()) for k in sm if k.startswith('excluded_')},'missing_style_fraction':float(df.style_long_share.isna().mean()),'advanced_pressure_fraction':float((df.x>60).mean()),'counterpress_fraction':float(df.counterpress.mean()),'median_flip_distance':float(sm.median_link_distance_flip.median()),'median_same_distance':float(sm.median_link_distance_same.median()),'feature_missingness':{k:float(v) for k,v in df.isna().mean().items() if v>0},'elapsed_seconds':round(time.time()-start)}
 (OUT/'audit_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
