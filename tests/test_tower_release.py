import json

import pytest

from embodied_project.artifacts import digest
from embodied_project.evaluation.tower_policy import CONDITIONS, layout_counts
from embodied_project.policy.registry import policies
from embodied_project.policy.tower_plugin import BASE_ARTIFACT, SELECTED_ARTIFACT
from embodied_project.workspace import PROJECT_ROOT


@pytest.mark.parametrize('split,start,layouts', [('confirm', 6_100_000, 256), ('test', 7_000_000, 512)])
def test_published_layouts_match_the_default_policy_and_its_parent(split, start, layouts):
    spec = policies()['tower_rl']
    for name, options, artifact in [('base', {'artifact': BASE_ARTIFACT}, BASE_ARTIFACT),
                                    ('selected', {}, SELECTED_ARTIFACT)]:
        configured = spec.configure('tower', options)
        assert configured['artifact'] == artifact
        path = PROJECT_ROOT / 'outputs' / 'tower' / 'release' / split / f'{name}.json'
        report = json.loads(path.read_bytes())
        assert report['plan'] == dict(base=configured['sha256'], checkpoint=None, layouts=layouts,
                                      seed=start, gains=[1., 1.])
        assert layout_counts(report['episodes'], start, layouts) == report['counts']


def test_layout_counts_detects_a_duplicate_even_when_the_total_matches():
    rows = [dict(seed=4, condition=c, targeted=n, success=True, lift=True, flight=True)
            for c, n in CONDITIONS]
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match='duplicate'):
        layout_counts(rows, 4, 1)


def test_feedback_uses_the_published_base_and_binds_the_selected_observer():
    from embodied_project.policy.tower_plugin import GRASP_OBSERVER

    candidate = 'outputs/tower/gpu-20261208/feedback.pt'
    configured = policies()['tower_rl'].configure('tower', {'feedback': candidate})
    assert configured['artifact'] == SELECTED_ARTIFACT
    assert configured['sha256'] == digest(PROJECT_ROOT / SELECTED_ARTIFACT)
    assert configured['feedback_sha256'] == digest(PROJECT_ROOT / candidate)
    assert configured['observer_sha256'] == digest(PROJECT_ROOT / GRASP_OBSERVER)


def test_standard_suite_uses_the_training_camera_draws_and_near_region():
    from embodied_project.evaluation.config import configure_suite, episodes
    from embodied_project.evaluation.tower_suite import CASES
    from embodied_project.sim.observation_conditions import scene_record

    cfg = configure_suite({"jobs": [{"task": "tower", "controller": "tower_rl", "seeds": [13],
        "wrist_camera_profile": "course", "cases": list(CASES)}]})
    job = cfg["jobs"][0]
    assert job["recording"] == "trajectory"
    full, strong, near = episodes(job)
    assert full["region"] == strong["region"] == [[0, 0], [1, 1]]
    assert near["region"] == [[0, 0], [.5, .5]]
    expected = scene_record("tower", 13, "strong")
    assert all(near["perturbation"][k] == strong["perturbation"][k] == expected[k] for k in ("mounts", "images"))


def test_released_workbench_scores_and_replays_cover_the_same_layouts():
    from embodied_project.data.trajectory import Trajectory
    from embodied_project.evaluation.tower_suite import CASES, paired_results
    from embodied_project.experiments.runs import read_run

    source = PROJECT_ROOT / "outputs/tower/gpu-20261208"
    plan = json.loads((source / "plan.json").read_bytes())
    start, size = plan["evaluation"]
    expected = {(case["name"], seed) for case in CASES for seed in range(start, start + size)}
    reports = {}
    for role in ("base", "feedback"):
        name = f"tower-{source.name}-{role}"
        folder = PROJECT_ROOT / "outputs/evaluation" / name
        reports[role] = folder
        report = read_run(PROJECT_ROOT, "e~" + name)
        assert report["state"] == "completed"
        rows = report["episodes"]
        assert {(r["case"], r["seed"]) for r in rows} == expected
        assert len(rows) == len(expected)
        for row in rows:
            assert row["trajectory_id"] == f"sim~{name}~{row['episode_id']}"
            assert (folder / row["trajectory"]).is_file()
        for case in CASES:
            sample = next(r for r in rows if r["case"] == case["name"])
            trace = Trajectory.load(folder / sample["trajectory"])
            assert trace.metadata["episode_id"] == sample["episode_id"]
            assert trace.metadata["pose_replay"]["optics"]["wrist_camera_profile"] == "course"
            assert len(trace.times) == sample["steps"] + 1
    assert paired_results(source, reports) == json.loads((source / "recorded-evaluation.json").read_bytes())
