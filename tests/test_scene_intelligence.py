import sqlite3

import pytest

from src.implicit_geometry import compile_field, extract_mesh
from src.object_skeleton import skeleton
from src.scene_intelligence import SceneIntelligence
from src.scene_mesh import TriangleMesh
from src.shape_analysis import contact


class WorldFixture:
    """Minimal geometry registry contract; actual SceneWorld integration separately."""
    def __init__(self, path):
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('CREATE TABLE IF NOT EXISTS objects(id TEXT PRIMARY KEY, revision INTEGER, active INTEGER)')
        self.db.commit()
        self.meshes={}

    def add(self, ident, shift=0):
        self.meshes[ident]=TriangleMesh([(shift,0,0),(shift+1,0,0),(shift,1,0),(shift,0,1)],
            [(0,2,1),(0,1,3),(0,3,2),(1,2,3)])
        with self.db:
            self.db.execute('INSERT INTO objects VALUES (?,1,1) ON CONFLICT(id) DO UPDATE SET revision=revision+1',(ident,))

    def objects(self):
        return [{'id':i,'revision':r,'name':i} for i,r in self.db.execute('SELECT id,revision FROM objects WHERE active=1')]

    def inspect(self,i):
        return {'bounds':self.meshes[i].bounds}

    def contact(self,a,b,**kw):
        return contact(self.meshes[a],self.meshes[b],**kw)


def test_knowledge_dependency_cycle_and_staleness(tmp_path):
    path=tmp_path/'world.db'
    w=WorldFixture(path)
    for i in 'abc': w.add(i)
    k=SceneIntelligence(w)
    k.remember(subject='a',predicate='role',value='trunk',source='user',scope='intent',subject_revision=1)
    k.remember(subject='a',predicate='role',value='branch',source='model',subject_revision=1)
    k.remember(subject='b',predicate='part_of',target='a',scope='intent',subject_revision=1,target_revision=1)
    k.remember(subject='c',predicate='depends_on',target='b',subject_revision=1,target_revision=1)
    assert k.dependencies('a')['affected']==['b','c']
    assert k.dependencies('c')['prerequisites']==['b','a']
    with pytest.raises(ValueError,match='cycle'):
        k.remember(subject='a',predicate='depends_on',target='c',subject_revision=1,target_revision=1)
    w.add('a')
    assert k.knowledge('a')['total']==2  # persistent user intent and part relation
    assert {r['status'] for r in k.knowledge('a',include_stale=True)['items']}=={'current','stale_revision'}
    with pytest.raises(ValueError,match='revision'):
        k.remember(subject='a',predicate='role',value='old',subject_revision=1)
    k.remember(subject='a',predicate='role',source='model',subject_revision=2,retire=True)
    assert k.knowledge('a',include_stale=True)['total']==2
    w.db.close()
    w=WorldFixture(path); k=SceneIntelligence(w)
    assert k.dependencies('a')['affected']==['b','c']
    with w.db: w.db.execute("UPDATE objects SET active=0 WHERE id='b'")
    assert k.dependencies('a')['affected']==[]
    assert any(r['status']=='deleted_object' for r in k.knowledge('a',include_stale=True)['items'])
    w.db.close()


def test_measured_graph_not_semantic_fact(tmp_path):
    w=WorldFixture(tmp_path/'world.db'); w.add('a');w.add('b',1);w.add('c',3)
    k=SceneIntelligence(w)
    g=k.graph(max_pairs=3)
    assert len(g['measured_edges'])==3 and not g['truncated']
    assert g['measured_edges'][0]['status']=='surface_contact'
    assert g['measured_edges'][-1]['status']=='separated_surfaces'
    assert g['semantic_assertions']==[] and not g['support_or_collision_certified']
    assert k.graph(max_pairs=1)['truncated']
    w.db.close()


def mesh(nodes):
    r=extract_mesh(compile_field(nodes),depth=5)
    return TriangleMesh(r['vertices'],r['triangles'])


@pytest.fixture
def skeleton_deps():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")


def test_capsule_skeleton(skeleton_deps):
    m=mesh([{'kind':'capsule','a':[0,0,-1],'b':[0,0,1],'radius':.25}])
    r=skeleton(m)
    assert r['graph_components']==1 and r['cycle_rank']==0
    assert len(r['endpoints'])==2 and not r['branch_candidates']
    assert r['fallback_components']==0 and not r['skeleton_certified']


def test_branch_skeleton(skeleton_deps):
    m=mesh([{'kind':'capsule','a':[0,0,-1],'b':[0,0,.2],'radius':.25},
        {'kind':'capsule','a':[0,0,.1],'b':[.8,0,1],'radius':.2},
        {'kind':'capsule','a':[0,0,.1],'b':[-.8,0,1],'radius':.2},
        {'kind':'union','left':0,'right':1},{'kind':'union','left':3,'right':2}])
    r=skeleton(m)
    assert r['graph_components']==1 and r['cycle_rank']==0
    assert len(r['endpoints'])==3 and len(r['branch_candidates'])==1


def test_torus_skeleton(skeleton_deps):
    r=skeleton(mesh([{'kind':'torus','center':[0,0,0],'radius':1,'tube':.3}]))
    assert r['graph_components']==1 and r['cycle_rank']==1 and not r['endpoints']


def test_open_and_budget_rejected(skeleton_deps):
    m=TriangleMesh([(0,0,0),(1,0,0),(0,1,0)],[(0,1,2)])
    with pytest.raises(ValueError,match='closed'): skeleton(m)
    m=mesh([{'kind':'sphere','center':[0,0,0],'radius':1}])
    with pytest.raises(ValueError,match='budget'): skeleton(m,ray_budget=2)
