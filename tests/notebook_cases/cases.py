from dataclasses import replace
from . import case_3_1 as a, case_3_2 as b, case_4 as c, case_5 as e, case_6_1 as f, case_6_2 as g, case_7_1 as h, case_7_2 as i, case_rfg as j

def cases():
    yield "3_1", a.CircularPlateProblem(a.PHYSICS)
    for beta in b.BETAS:
        for bc in b.BCS:
            yield f"3_2-{bc}-{beta}", b.AnnularPlateProblem(replace(b.PHYSICS,b_over_a=beta,edge_bc=bc))
    for bc in c.EDGE_BCS:
        yield f"4-{bc}", c.CentralPointLoadProblem(replace(c.PHYSICS,edge_bc=bc))
    for k,v in e.CASES.items(): yield f"5-{k}", e.EdgeMomentProblem(v)
    for k,v in f.PROBLEMS.items(): yield f"6_1-{k}", v
    for k,v in g.PROBLEMS.items(): yield f"6_2-{k}", v
    for k,v in h.PROBLEMS.items(): yield f"7_1-{k[0]}-{k[1]}", v
    for k,v in i.PROBLEMS.items(): yield f"7_2-{k}", v
    for k in j.CASES: yield f"rfg-{k[0]}-{k[1]}-{k[2]}", j.problem_for(k)
