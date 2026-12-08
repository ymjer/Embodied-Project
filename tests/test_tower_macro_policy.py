import numpy as np

from embodied_project.policy.tower import local_macro_delta


def test_relative_macro_uses_the_selected_action_only_inside_its_image_cell():
    base = np.arange(7, dtype=float)
    grid = np.zeros((2, 2, 9))
    grid[1, 0, [0, 8]] = [.003, -.002]
    model = dict(macro_lower=np.array([0., -1.]), macro_upper=np.array([2., 1.]), macro_delta=grid)
    np.testing.assert_array_equal(local_macro_delta(model, np.array([1., -.5]), base),
                                  np.pad(base, (0, 2)) + grid[1, 0])
    for xy in ([.2, .5], [2., -.5], [-.1, 0.]):
        assert local_macro_delta(model, np.array(xy), base) is base
    assert local_macro_delta({}, np.zeros(2), base) is base


def test_course_ablations_share_localization_and_isolate_learned_actions():
    from embodied_project.conventions import DEFAULT_INITIAL_QPOS_RAD
    from embodied_project.policy import PolicyContext, policies

    registry = policies()
    ctx = PolicyContext("tower")
    actors = {key: registry[key].build(ctx, registry[key].configure("tower", {}))
              for key in ("tower_rl", "tower_geometry", "tower_imitation")}
    published = actors["tower_rl"]
    xy = published.model["demo_xy"][0]
    start = np.array(DEFAULT_INITIAL_QPOS_RAD)
    for key, clone in (("tower_geometry", False), ("tower_imitation", True)):
        actor = actors[key]
        assert actor.required_cameras == published.required_cameras == ("front",)
        for field in ("camera", "camera_reference", "camera_correction"):
            np.testing.assert_array_equal(actor.model[field], published.model[field])
        actor.start(xy, start)
        expected = published.plan(xy, start, np.zeros(5), clone=clone)
        np.testing.assert_array_equal(actor.commands, expected)
        assert actor.required_cameras == ()
    assert not np.array_equal(actors["tower_geometry"].commands, actors["tower_imitation"].commands)
