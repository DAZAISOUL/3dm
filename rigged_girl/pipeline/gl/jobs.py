# Frame schedule of the preview video (15 fps). Non-looping clips include their ring-down tail.
import sys; sys.path.insert(0, '/home/claude/rig')
import phys
jobs = []
def add(clip, ts, yaw, label):
    for t in ts: jobs.append((len(jobs), clip, t, yaw(t) if callable(yaw) else yaw, label))
full = lambda c: [min(i / 15, phys.duration(c)) for i in range(int(phys.duration(c) * 15) + 1)]
add('jelly_test', full('jelly_test'), 90, 'jelly test (side)')
add('jelly_test', full('jelly_test'), 28, 'jelly test (3/4)')
add('idle', [i / 15 for i in range(0, 37)], lambda t: t / 2.4 * 360, 'turntable')
add('idle', [i / 15 for i in range(0, 61)], 28, 'idle')
add('walk', [(i / 15) % 1.1 for i in range(0, 50)], 28, 'walk')
add('run', [(i / 15) % 0.6 for i in range(0, 40)], 28, 'run')
add('walk', [(i / 15) % 1.1 for i in range(0, 33)], 90, 'walk (side)')
add('run', [(i / 15) % 0.6 for i in range(0, 30)], 90, 'run (side)')
add('jump', full('jump'), 90, 'jump (side)')
for cl, lab in (('jump', 'jump'), ('turn', 'turn 180'), ('sit_down', 'sit down'), ('stand_up', 'stand up')): add(cl, full(cl), 28, lab)
add('wave', [(i / 15) % 2.4 for i in range(0, 37)], 15, 'wave')
starts = {}
for k, clip, t, yaw, label in jobs: starts.setdefault(label + ('' if label != 'jump' or True else ''), k)
