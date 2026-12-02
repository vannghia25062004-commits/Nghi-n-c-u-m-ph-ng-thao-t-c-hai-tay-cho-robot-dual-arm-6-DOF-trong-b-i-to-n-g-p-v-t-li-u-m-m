"""Sinh cac file phia MATLAB/Simulink tu mo hinh MuJoCo hai tay UR5e (dean_yumi/ur_dual.xml) - MOT nguon su that duy nhat:
  ur_model.json      thong so hinh hoc/khoi luong tung than (thong so cac than cua mo hinh Simscape Multibody)
  ur_stl/*.stl       mesh tung than (Simscape File Solid doc STL)
  fk_tcp.m           dong hoc thuan TCP (MATLAB Function trong Simulink), 12 khop
  ur_asset.xml, ur_body.xml, ur_act.xml   canh tay hien thi trong cua so MuJoCo cua co-sim
Chay:  python export_ur_model.py        (sau khi doi vi tri chan de: python ../dean_yumi/make_ur_mjcf.py roi chay lai file nay)"""
import os, sys, json, glob
import numpy as np, mujoco, trimesh
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'dean_yumi'))
XML = os.path.join(HERE, '..', 'dean_yumi', 'ur_scene.xml')
m = mujoco.MjModel.from_xml_path(XML)
MESH = {1: 'shoulder', 2: 'upperarm', 3: 'forearm', 4: 'wrist1', 5: 'wrist2', 6: 'wrist3', 0: 'base'}
RGBA = {'black': [0.033, 0.033, 0.033, 1], 'jointgray': [0.278, 0.278, 0.278, 1], 'linkgray': [0.82, 0.82, 0.82, 1], 'urblue': [0.49, 0.678, 0.8, 1]}


def bid(n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)


def body_info(n):
    b = bid(n)
    j = m.body_jntadr[b]
    d = dict(name=n, parent=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_parentid[b])),
             pos=m.body_pos[b].tolist(), quat=m.body_quat[b].tolist(), mass=float(m.body_mass[b]),
             ipos=m.body_ipos[b].tolist(), iquat=m.body_iquat[b].tolist(), inertia=m.body_inertia[b].tolist(), joint=None)
    if m.body_jntnum[b] > 0:
        d['joint'] = dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), type='revolute' if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else 'prismatic',
                          axis=m.jnt_axis[j].tolist(), range=m.jnt_range[j].tolist())
    return d


# ---- mesh tung than (hop nhat cac mesh hien thi) ----
os.makedirs(os.path.join(HERE, 'ur_stl'), exist_ok=True)
for k, nm in MESH.items():
    fs = sorted(glob.glob(os.path.join(HERE, 'ur_assets', f'{nm}_*.obj'))) + glob.glob(os.path.join(HERE, 'ur_assets', f'{nm}.obj'))
    ms = [trimesh.load(f, force='mesh', process=False) for f in fs]
    mm = trimesh.util.concatenate(ms); mm.export(os.path.join(HERE, 'ur_stl', f'ur_{nm}.stl'))
    mr = mm.copy(); mr.vertices = mr.vertices * np.array([1.0, -1.0, 1.0]); mr.invert(); mr.export(os.path.join(HERE, 'ur_stl', f'ur_{nm}_m.stl'))   # ban phan chieu (y -> -y) cho tay doi xung guong
palm = trimesh.util.concatenate([trimesh.creation.cylinder(radius=0.036, height=0.03, transform=trimesh.transformations.translation_matrix([0, 0, 0.015])),
                                 trimesh.creation.box(extents=[0.06, 0.03, 0.05], transform=trimesh.transformations.translation_matrix([0, 0, 0.055]))])
palm.export(os.path.join(HERE, 'ur_stl', 'ur_gripper_palm.stl'))
trimesh.creation.box(extents=[0.008, 0.024, 0.095]).export(os.path.join(HERE, 'ur_stl', 'ur_gripper_finger.stl'))

# ---- ur_model.json ----
from make_ur_mjcf import MIRROR_SIDE, MIRROR
ET0 = None
if not MIRROR: MIRROR_SIDE = 'none'
model = dict(arms={}, tcp=[0, 0, 0.13])
for s in ('l', 'r'):
    L = [body_info(f'ur_link_{i}_{s}') for i in range(7)]
    suf = '_m' if s == MIRROR_SIDE else ''
    for i, d in enumerate(L): d['stl'] = f'ur_{MESH[i]}{suf}.stl'
    g = body_info(f'gripper_{s}_base'); g['stl'] = 'ur_gripper_palm.stl'
    f1 = body_info(f'gripper_{s}_finger_r'); f2 = body_info(f'gripper_{s}_finger_l')
    f1['stl'] = f2['stl'] = 'ur_gripper_finger.stl'
    model['arms'][s] = dict(links=L, gripper=g, fingers=[f1, f2])
json.dump(model, open(os.path.join(HERE, 'ur_model.json'), 'w'), indent=1)


# ---- fk_tcp.m ----
def quat_mat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def T4(pos, quat):
    T = np.eye(4); T[:3, :3] = quat_mat(quat); T[:3, 3] = pos; return T


def mat(T): return '[' + '; '.join(' '.join(f'{x:.9g}' for x in row) for row in T) + ']'


lines = ['function p = fk_tcp(q)', '%#codegen',
         '% Dong hoc thuan TCP cua hai tay UR5e, cong thuc giong ur_kin.fk_chain (Python/MuJoCo), he toa do the gioi.',
         '%   q (12x1) = [ql(1..6); qr(1..6)] rad: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3',
         '%   p (6x1)  = [TCP_trai; TCP_phai] (m)',
         '% Hang so (than de, T co dinh giua cac link, truc khop, TCP) duoc SINH TU DONG tu ur_dual.xml bang export_ur_model.py, khong sua tay.',
         'p = zeros(6,1);', 'for s = 1:2', '    [Tf, ax, id, tcp] = chain_data(s);', '    T = eye(4);', '    for k = 1:size(Tf,3)', '        T = T * Tf(:,:,k);',
         '        if id(k) > 0', '            T = T * rotz_axis(ax(:,k), q(6*(s-1) + id(k)));', '        end', '    end',
         '    pp = T * [tcp; 1];', '    p(3*(s-1)+(1:3)) = pp(1:3);', 'end', 'end', '',
         'function R = rotz_axis(a, th)', 'K = [0 -a(3) a(2); a(3) 0 -a(1); -a(2) a(1) 0];', 'R = eye(4);',
         'R(1:3,1:3) = eye(3) + sin(th)*K + (1-cos(th))*(K*K);', 'end', '', 'function [Tf, ax, id, tcp] = chain_data(s)',
         'Tf = zeros(4,4,8); ax = zeros(3,8); id = zeros(1,8); tcp = zeros(3,1);']
for si, s in enumerate(('l', 'r')):
    lines.append(f'if s == {si+1}')
    A = model['arms'][s]
    seq = [(A['links'][0], 0)] + [(A['links'][i], i) for i in range(1, 7)] + [(A['gripper'], 0)]
    for k, (d, jid) in enumerate(seq, start=1):
        lines.append(f'    Tf(:,:,{k}) = {mat(T4(d["pos"], d["quat"]))};')
        if d['joint']:
            ax = np.array(d['joint']['axis']); lines.append(f'    ax(:,{k}) = [{ax[0]:.9g}; {ax[1]:.9g}; {ax[2]:.9g}];')
        lines.append(f'    id({k}) = {jid};')
    lines.append(f'    tcp = [{model["tcp"][0]}; {model["tcp"][1]}; {model["tcp"][2]}];')
    lines.append('end' if si == 1 else 'end')
lines += ['end', '']
open(os.path.join(HERE, 'fk_tcp.m'), 'w', encoding='utf-8').write('\n'.join(lines))

# ---- ban hien thi trong cua so MuJoCo cua co-sim ----
src = __import__('xml.etree.ElementTree', fromlist=['x']).parse(os.path.join(HERE, '..', 'dean_yumi', 'ur_dual.xml')).getroot()
meshes = src.find('asset').findall('mesh')
open(os.path.join(HERE, 'ur_asset.xml'), 'w').write(''.join(f'    <mesh name="u_{mm.get("name") or os.path.splitext(mm.get("file"))[0]}" file="{mm.get("file")}"' + (f' scale="{mm.get("scale")}"' if mm.get('scale') else '') + '/>\n' for mm in meshes))
vis_by_body = {}
for b in src.iter('body'):
    gs = []
    for g in b.findall('geom'):
        if g.get('mesh'): gs.append(f'<geom type="mesh" mesh="u_{g.get("mesh")}" rgba="{" ".join(str(x) for x in RGBA.get(g.get("material"), [0.7, 0.7, 0.7, 1]))}" contype="0" conaffinity="0" density="0"/>')
        elif g.get('type') in ('box', 'cylinder'):
            gs.append(f'<geom type="{g.get("type")}" size="{g.get("size")}" pos="{g.get("pos", "0 0 0")}" rgba="{g.get("rgba")}" contype="0" conaffinity="0" density="0"/>')
    vis_by_body[b.get('name')] = gs


def emit(el, ind):
    out = []
    pad = '  ' * ind
    out.append(f'{pad}<body name="{el.get("name")}" pos="{el.get("pos", "0 0 0")}"' + (f' quat="{el.get("quat")}"' if el.get('quat') else '') + '>')
    out.append(f'{pad}  <inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>')
    for j in el.findall('joint'):
        out.append(f'{pad}  <joint name="{j.get("name")}" type="{j.get("type", "hinge")}" axis="{j.get("axis", "0 0 1")}" range="{j.get("range")}" damping="0" armature="0.01"/>')
    for g in vis_by_body.get(el.get('name'), []): out.append(f'{pad}  {g}')
    for c in el.findall('body'): out += emit(c, ind + 1)
    out.append(f'{pad}</body>')
    return out


# hinge mac dinh axis: lay tu mo hinh (menagerie dung class -> axis khong co trong thuoc tinh) => ghi truc that tu MuJoCo
body_xml = []
for s in ('l', 'r'):
    root_el = [b for b in src.find('worldbody').findall('body') if b.get('name') == f'ur_link_0_{s}'][0]
    # dien truc khop that
    for j in root_el.iter('joint'):
        jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.get('name')); j.set('axis', ' '.join(f'{x:.6g}' for x in m.jnt_axis[jj]))
        if m.jnt_type[jj] == mujoco.mjtJoint.mjJNT_SLIDE: j.set('type', 'slide')
    body_xml += emit(root_el, 2)
open(os.path.join(HERE, 'ur_body.xml'), 'w').write('\n'.join(body_xml) + '\n')
acts = []
for s in ('l', 'r'):
    for k in range(6): acts.append(f'    <position name="a_ur_joint_{k+1}_{s}" joint="ur_joint_{k+1}_{s}" kp="2000" kv="10"/>')
for s in ('l', 'r'):
    for n in ('', '_m'): acts.append(f'    <position name="a_gripper_{s}_joint{n}" joint="gripper_{s}_joint{n}" kp="500" kv="10"/>')
open(os.path.join(HERE, 'ur_act.xml'), 'w').write('\n'.join(acts) + '\n')
print('OK: ur_model.json, ur_stl/, fk_tcp.m, ur_asset.xml, ur_body.xml, ur_act.xml')
