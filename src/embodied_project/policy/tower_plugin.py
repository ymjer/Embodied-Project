"""Workbench entry point for the pretrained RGB tower controller."""
from embodied_project.artifacts import asset_path, digest
from embodied_project.policy.registry import PolicySpec
from embodied_project.policy.tower import TowerPolicy


BASE_ARTIFACT = 'models/policies/tower.npz'
SELECTED_ARTIFACT = 'models/policies/tower-near-base.npz'
GRASP_OBSERVER = 'models/vision/tower-grasp-dual.pt'


def configure(task, options, root):
    artifact = options.get('artifact', SELECTED_ARTIFACT)
    signature = digest(asset_path(root, artifact))
    if options.get('sha256', signature) != signature:
        raise ValueError('Tower policy checkpoint SHA-256 mismatch')
    pinned = dict(options, artifact=artifact, sha256=signature)
    if 'feedback' in options:
        for name, path in (('feedback_sha256', options['feedback']), ('observer_sha256', GRASP_OBSERVER)):
            sha = digest(asset_path(root, path))
            if options.get(name, sha) != sha:
                raise ValueError('Tower feedback or observer SHA-256 mismatch')
            pinned[name] = sha
    return pinned


def build(context, options):
    pinned = configure(context.task, options, context.root)
    base = asset_path(context.root, pinned['artifact'])
    if 'feedback' in pinned:
        from embodied_project.policy.tower_feedback import FeedbackPolicy, ReturnSelector
        selector = ReturnSelector.load(asset_path(context.root, pinned['feedback']),
                                       asset_path(context.root, GRASP_OBSERVER), pinned['sha256'])
        return FeedbackPolicy(TowerPolicy(base), selector)
    return TowerPolicy(base)


spec = PolicySpec('tower_rl', '绿块举塔颠接', build, ('tower',), {
    'artifact': {'label': '策略权重'},
    'sha256': {'label': '策略 SHA-256'},
    'feedback': {'label': '抓取反馈权重'},
    'feedback_sha256': {'label': '抓取反馈 SHA-256'},
    'observer_sha256': {'label': '夹持观察模型 SHA-256'},
}, resolve=configure, input_mode=lambda _: 'camera', on_demand=True)
