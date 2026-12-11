"""Revision-aware scene knowledge, dependency analysis and spatial relationship evidence.

SQLite events persist alongside SceneWorld geometry. Semantic assertions are not
measurements; user/model/import provenance is explicit. No geometry is mutated.
"""
import json
from collections import defaultdict, deque
from math import dist, isfinite


FACTS = {'label','role','material_intent','design_intent','description'}
RELATIONS = {'part_of','depends_on','attached_to','supports','aligned_with','adjacent_to','same_assembly'}
# All dependency arrows are dependent -> prerequisite, except supports.
DEPENDENCIES = {'part_of','depends_on','attached_to','supports'}


def _text(value, maximum=256):
    if not isinstance(value,str) or not value.strip() or len(value)>maximum or any(ord(c)<32 for c in value):
        raise ValueError('Invalid semantic text')
    return value.strip()


def _limit(value, maximum=128):
    if type(value) is not int or not 1<=value<=maximum:
        raise ValueError('Invalid graph budget')
    return value


class SceneIntelligence:
    def __init__(self, world):
        self.world, self.db = world, world.db
        with self.db:
            self.db.execute('''CREATE TABLE IF NOT EXISTS semantic_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT NOT NULL,
                predicate TEXT NOT NULL, target TEXT NOT NULL, value TEXT NOT NULL,
                source TEXT NOT NULL, scope TEXT NOT NULL, subject_revision INTEGER NOT NULL,
                target_revision INTEGER, confidence REAL, note TEXT NOT NULL, retired INTEGER NOT NULL,
                FOREIGN KEY(subject) REFERENCES objects(id))''')
            self.db.execute('''CREATE INDEX IF NOT EXISTS semantic_lookup
                ON semantic_events(subject,predicate,target,source,seq)''')

    def _objects(self):
        return {o['id']:o for o in self.world.objects()}

    def _latest(self, objects, include_stale=False):
        # Independent sources are never overwritten by another source.
        query = '''SELECT seq,subject,predicate,target,value,source,scope,subject_revision,
                          target_revision,confidence,note,retired FROM semantic_events
                   WHERE seq IN (SELECT MAX(seq) FROM semantic_events
                                 GROUP BY subject,predicate,target,source) ORDER BY seq'''
        for row in self.db.execute(query):
            seq,s,p,t,v,source,scope,sr,tr,c,note,retired=row
            if retired:
                continue
            state = 'current'
            if s not in objects or (t and t not in objects):
                state = 'deleted_object'
            elif scope=='observation' and (objects[s]['revision']!=sr or (t and objects[t]['revision']!=tr)):
                state = 'stale_revision'
            if state!='current' and not include_stale:
                continue
            yield dict(seq=seq,subject=s,predicate=p,target=t or None,value=json.loads(v),source=source,
                       scope=scope,subject_revision=sr,target_revision=tr,confidence=c,note=note,status=state,
                       evidence_class=('user_intent' if source=='user' else 'proposed_intent') if scope=='intent' else 'unverified_assertion')

    @staticmethod
    def _dependency(row):
        a,b = row['subject'],row['target']
        if row['predicate'] not in DEPENDENCIES or not b:
            return None
        return (b,a) if row['predicate']=='supports' else (a,b)

    def remember(self, *, subject, predicate, value=None, target=None, source='model', scope='observation',
                 confidence=None, note='', subject_revision=None, target_revision=None, retire=False):
        """Append a source-scoped assertion or retirement with optimistic revision checks."""
        if source not in {'user','model','import'} or scope not in {'intent','observation'} or type(retire) is not bool:
            raise ValueError('Invalid semantic provenance or scope')
        if predicate not in FACTS|RELATIONS:
            raise ValueError('Unknown semantic predicate')
        subject = _text(subject)
        target = _text(target) if target is not None else ''
        if (predicate in RELATIONS)!=bool(target) or subject==target:
            raise ValueError('Relation needs a distinct target; facts have no target')
        if confidence is not None and (type(confidence) not in (int,float) or not isfinite(confidence) or not 0<=confidence<=1):
            raise ValueError('Invalid subjective confidence')
        if note:
            note=_text(note,512)
        if predicate in FACTS:
            value = None if retire else _text(value,512)
        elif value is not None:
            raise ValueError('Relation value must be null')
        # Acquire the SQLite writer lock before reading revisions and validating cycles.
        self.db.execute('BEGIN IMMEDIATE')
        try:
            objects=self._objects()
            if subject not in objects or (target and target not in objects):
                raise KeyError('Unknown or retired object identity')
            sr=objects[subject]['revision']; tr=objects[target]['revision'] if target else None
            if type(subject_revision) is not int or sr!=subject_revision or (target and (type(target_revision) is not int or tr!=target_revision)):
                raise ValueError('Stale or missing semantic revision')
            existing=list(self._latest(objects))
            if not retire and predicate in DEPENDENCIES:
                candidate=self._dependency(dict(subject=subject,target=target,predicate=predicate))
                graph=defaultdict(set)
                for row in existing:
                    pair=self._dependency(row)
                    if pair and (row['subject'],row['predicate'],row['target'],row['source'])!=(subject,predicate,target,source):
                        graph[pair[0]].add(pair[1])
                a,b=candidate
                stack=[b]; seen=set()
                while stack:
                    n=stack.pop()
                    if n==a:
                        raise ValueError('Dependency cycle')
                    if n not in seen:
                        seen.add(n); stack.extend(graph[n])
            if self.db.execute('SELECT COUNT(*) FROM semantic_events').fetchone()[0]>=50_000:
                raise ValueError('Semantic event budget exhausted')
            cur=self.db.execute('''INSERT INTO semantic_events(subject,predicate,target,value,source,scope,
                subject_revision,target_revision,confidence,note,retired) VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                (subject,predicate,target,json.dumps(value),source,scope,sr,tr,confidence,note,int(retire)))
            seq=cur.lastrowid
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        return {'seq':seq,'status':'retired' if retire else 'recorded','source':source,'geometry_changed':False}

    def knowledge(self, object_id=None, *, include_stale=False, offset=0, limit=64):
        _limit(limit,256)
        if type(offset) is not int or offset<0 or type(include_stale) is not bool:
            raise ValueError('Invalid knowledge pagination')
        objects=self._objects()
        rows=[r for r in self._latest(objects,include_stale) if object_id is None or object_id in (r['subject'],r['target'])]
        return {'items':rows[offset:offset+limit],'total':len(rows),'offset':offset,
                'truncated':offset+limit<len(rows)}

    def dependencies(self, object_id, *, limit=128):
        """Transitive affected objects and prerequisites from current semantic declarations."""
        _limit(limit,512); objects=self._objects()
        if object_id not in objects:
            raise KeyError(object_id)
        outgoing,incoming=defaultdict(set),defaultdict(set)
        for row in self._latest(objects):
            pair=self._dependency(row)
            if pair:
                a,b=pair; outgoing[a].add(b); incoming[b].add(a)
        def walk(graph):
            seen={object_id}; queue=deque([object_id]); result=[]
            while queue:
                for n in sorted(graph[queue.popleft()]):
                    if n not in seen:
                        seen.add(n); result.append(n); queue.append(n)
            return result
        affected,prerequisites=walk(incoming),walk(outgoing)
        return {'id':object_id,'affected':affected[:limit],'prerequisites':prerequisites[:limit],
                'affected_total':len(affected),'prerequisite_total':len(prerequisites),
                'truncated':max(len(affected),len(prerequisites))>limit,
                'source':'semantic_declarations','geometry_verified':False}

    @staticmethod
    def world_bounds(nodes, ident):
        return next(n['measurements']['bounds'] for n in nodes if n['id']==ident)

    def graph(self, *, object_ids=None, tolerance=.01, max_pairs=32, pair_budget=2000):
        """Bounded scene graph combining measured surface proximity with distinct assertions."""
        _limit(max_pairs,128); _limit(pair_budget,10000)
        if type(tolerance) not in (int,float) or not isfinite(tolerance) or tolerance<=0:
            raise ValueError('Invalid relationship tolerance')
        objects=self._objects()
        if object_ids is None:
            ids=sorted(objects)[:32]
        else:
            if (not isinstance(object_ids,list) or len(object_ids)>32
                    or any(not isinstance(i,str) for i in object_ids)
                    or len(set(object_ids))!=len(object_ids)):
                raise ValueError('Expected at most 32 distinct object IDs')
            ids=object_ids
        nodes=[dict(objects[i],measurements=self.world.inspect(i)) for i in ids]
        candidates=[]
        for i,a in enumerate(nodes):
            for b in nodes[i+1:]:
                lo,hi=a['measurements']['bounds']; bl,bh=b['measurements']['bounds']
                gap=dist((0,0,0),tuple(max(x-v,u-y,0.) for x,y,u,v in zip(lo,hi,bl,bh)))
                candidates.append((gap,a['id'],b['id']))
        measured=[]
        for gap,a,b in sorted(candidates)[:max_pairs]:
            row={'subject':a,'target':b,'aabb_lower_bound':gap,'evidence_class':'geometry_measurement'}
            if gap>tolerance:
                row.update(status='separated_surfaces',surface_gap=None,lower_bound=gap,upper_bound=None,
                           complete=False,method='aabb_lower_bound')
            else:
                row.update(self.world.contact(a,b,pair_budget=pair_budget,tolerance=tolerance))
                row['method']='triangle_surface_gap'
            # World Z is the initial Blender-oriented up convention. These are
            # relative geometric observations, never assertions of support.
            low_a,high_a=self.world_bounds(nodes,a)
            low_b,high_b=self.world_bounds(nodes,b)
            row['relative_z'] = ('a_above_b' if low_a[2]>=high_b[2]-tolerance
                                 else 'b_above_a' if low_b[2]>=high_a[2]-tolerance
                                 else 'vertical_overlap')
            row['possible_support'] = (row['status']=='surface_contact'
                and row['relative_z']!='vertical_overlap'
                and all(min(high_a[i],high_b[i])>max(low_a[i],low_b[i]) for i in (0,1)))
            measured.append(row)
        allowed=set(ids)
        semantic=[r for r in self._latest(objects) if r['subject'] in allowed and (not r['target'] or r['target'] in allowed)]
        return {'nodes':nodes,'measured_edges':measured,'semantic_assertions':semantic[:256],
                'semantic_total':len(semantic),'object_total':len(objects),'pair_total':len(candidates),
                'truncated':(object_ids is None and len(objects)>32) or len(candidates)>max_pairs or len(semantic)>256,
                'up_axis_assumption':'world_Z','support_or_collision_certified':False}
