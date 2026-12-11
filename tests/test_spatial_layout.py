from src.construction_plan import ConstructionPlan


def test_alignment_rejects_horizontal_object_even_when_closed():
    plan = ConstructionPlan({"action":"plan","revision":0,"tasks":[{
        "id":"part","goal":"Vertical part","objects":["Part"],"strategy":"primitive",
        "alignment":[{"object":"Part","axis":2,"min_ratio":2}]}]}, 0)

    class World:
        def objects(self):
            return [{"id":"p","name":"Part","metadata":{}}]

        def certify(self,*args,**kwargs):
            return {"status":"certified","failures":[]}

    row = {"evaluated":{"triangles":12,"degenerate_triangles":0,"nonmanifold_edges":0,
                        "bounds":[[0,0,0],[4,1,1]]}}
    assert any("extent dominance" in x for x in plan.check(plan.active, {"Part":row}, World()))
    row["evaluated"]["bounds"] = [[0,0,0],[1,1,4]]
    assert not plan.check(plan.active, {"Part":row}, World())
