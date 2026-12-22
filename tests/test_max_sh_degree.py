from trigs.core.trainer import TrigsTrainingConfig, _sh_degree_for_step


def test_max_sh_degree_caps_the_warmup():
    steps = (0, 1000, 2500, 9000)
    assert [_sh_degree_for_step(TrigsTrainingConfig(), s, 3) for s in steps] == [0, 1, 2, 3]
    assert [_sh_degree_for_step(TrigsTrainingConfig(max_sh_degree=1), s, 3) for s in steps] == [0, 1, 1, 1]
    assert [_sh_degree_for_step(TrigsTrainingConfig(max_sh_degree=0), s, 3) for s in steps] == [0, 0, 0, 0]
