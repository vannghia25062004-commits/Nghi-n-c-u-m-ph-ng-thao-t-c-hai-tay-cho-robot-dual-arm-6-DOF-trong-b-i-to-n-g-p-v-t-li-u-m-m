"""Tao ur_dual.xml (hai tay UR5e + gripper hai ngon) va ur_scene.xml tu mo hinh UR5e cua MuJoCo Menagerie (ur5e_menagerie.xml + ur_assets/).
Chay:  python make_ur_mjcf.py            (dung vi tri chan de mac dinh)
Vi tri chan de nam trong BASES (x, y, z, yaw_do); goc toa do giu nguyen nhu truoc: mat ban z = 0, vai tam (0.38, 0)."""
import copy, os, sys, xml.etree.ElementTree as ET
HERE = os.path.dirname(os.path.abspath(__file__))

# chan de (m) va huong (do quanh z); 'l' o +y, 'r' o -y. Duoc chon bang quet tam voi (xem quet_chan_de.py)
BASES = {"l": (0.05, 0.50, 0.0, 180.0), "r": (0.05, -0.50, 0.0, 180.0)}
NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
MIRROR_SIDE = os.environ.get('UR_MIRROR_SIDE', 'l')     # tay nao la anh guong cua tay kia ('l': tay TRAI phan chieu, tay phai la UR5e goc)
MIRROR = True        # tay phai la anh guong cua tay trai (UR khong co ban 'tay phai' that: mo hinh phan chieu chi dung trong mo phong)
RANGE = [3.14159, 3.14159, 3.14159, 3.14159, 3.14159, 6.28318]       # gioi han khop (rad) dung trong mo phong va ke hoach


def _refl_pos(t):
    v = [float(a) for a in t.split()]; return f'{v[0]:.9g} {-v[1]:.9g} {v[2]:.9g}'


def _refl_quat(t):
    w, x, y, z = [float(a) for a in t.split()]; return f'{w:.9g} {-x:.9g} {y:.9g} {-z:.9g}'


def mirror_body(b, s, meshes_m):
    """Phan chieu cay than b qua mat phang y = 0 (M = diag(1,-1,1)): vi tri y -> -y, quat (w,x,y,z) -> (w,-x,y,-z) (M R M, van la phep quay that),
    truc khop quay a -> -M a (pseudo-vector; cung goc khop = tu the guong), truc truot a -> M a, mesh dung scale '1 -1 1'."""
    for e in b.iter():
        if e.get('pos'): e.set('pos', _refl_pos(e.get('pos')))
        if e.get('quat'): e.set('quat', _refl_quat(e.get('quat')))
        if e.tag == 'joint':
            a = [float(v) for v in e.get('axis').split()]
            a = [a[0], -a[1], a[2]] if e.get('type') == 'slide' else [-a[0], a[1], -a[2]]
            e.set('axis', ' '.join(f'{v:.9g}' for v in a))
        if e.tag == 'geom' and e.get('mesh'):
            meshes_m.add(e.get('mesh')); e.set('mesh', e.get('mesh') + '_m')


def build(bases=None, out=os.path.join(HERE, 'ur_dual.xml')):
    bases = bases or BASES
    src = ET.parse(os.path.join(HERE, 'ur5e_menagerie.xml')).getroot()
    root = ET.Element('mujoco', model='ur5e_dual')
    ET.SubElement(root, 'compiler', angle='radian', meshdir='ur_assets', autolimits='true')
    ET.SubElement(root, 'option', integrator='implicitfast')
    df = copy.deepcopy(src.find('default'))
    # khop mac dinh toan cuc (ap dung cho cac dinh vai cua flexcomp): giu nhu mo hinh YuMi cu, neu khong vai mat on dinh
    df.insert(0, ET.Element('joint', damping='1', armature='0.01'))
    root.append(df)
    root.append(copy.deepcopy(src.find('asset')))
    wb = ET.SubElement(root, 'worldbody')
    meshes_m = set()
    src_mesh_file = {m_.get('name') or os.path.splitext(m_.get('file'))[0]: m_.get('file') for m_ in src.find('asset').findall('mesh')}
    base0 = src.find('worldbody/body[@name="base"]')
    for s in ('l', 'r'):
        x, y, z, yaw = bases['r' if MIRROR_SIDE == 'l' else 'l'] if (s == MIRROR_SIDE and MIRROR) else bases[s]
        import math
        a = math.radians(yaw) + math.pi                  # menagerie: than 'base' quay 180 do quanh z (quat 0 0 0 -1)
        b = copy.deepcopy(base0)
        b.set('pos', f'{x} {y} {z}')
        b.set('quat', f'{math.cos(a/2):.6f} 0 0 {math.sin(a/2):.6f}')
        # doi ten than/khop, bo geom va cham (dung capsule trong DualArmSafety), them gripper
        for e in b.iter('body'):
            e.set('name', f'ur_link_{LINKS.index(e.get("name"))}_{s}') if e.get('name') in LINKS else None
        b.set('name', f'ur_link_0_{s}')
        for k, e in enumerate(b.iter('joint')):
            e.set('axis', e.get('axis') or '0 1 0')           # truc mac dinh cua lop ur5e: 0 1 0 (ghi ro de con phan chieu duoc)
            e.set('name', f'ur_joint_{k+1}_{s}')
            e.set('range', f'{-RANGE[k]} {RANGE[k]}')
            if 'class' in e.attrib: del e.attrib['class']
            e.set('damping', '1')
            e.set('armature', '0.05')
        for par in list(b.iter()):
            for g in list(par):
                if g.tag == 'geom' and g.get('class') in ('collision', 'eef_collision'):
                    par.remove(g)
        # gripper hai ngon, truc z = huong ra truoc (cung quy uoc TCP cu: tcp o z = 0.13 m, gripper_?_base)
        w3 = [e for e in b.iter('body') if e.get('name') == f'ur_link_6_{s}'][0]
        for g in list(w3):
            if g.tag == 'site': w3.remove(g)
        gb = ET.SubElement(w3, 'body', name=f'gripper_{s}_base', pos='0 0.1 0', quat='-1 1 0 0')
        ET.SubElement(gb, 'geom', type='cylinder', size='0.036 0.015', pos='0 0 0.015', rgba='0.15 0.15 0.15 1', contype='0', conaffinity='0')
        ET.SubElement(gb, 'geom', type='box', size='0.03 0.015 0.025', pos='0 0 0.055', rgba='0.25 0.25 0.28 1', contype='0', conaffinity='0')
        ET.SubElement(gb, 'site', name=f'tcp_{s}', pos='0 0 0.13', size='0.006', rgba='1 0 0 1', group='2')
        for nm, sx in (('r', 1.0), ('l', -1.0)):
            f = ET.SubElement(gb, 'body', name=f'gripper_{s}_finger_{nm}', pos=f'{0.0065*sx} 0 0.085')
            ET.SubElement(f, 'joint', name=f'gripper_{s}_joint' + ('' if nm == 'r' else '_m'), type='slide', range='0 0.025', axis=f'{sx} 0 0')
            ET.SubElement(f, 'geom', type='box', size='0.004 0.012 0.0475', pos=f'{0.0*sx} 0 0', rgba='0.7 0.7 0.7 1', mass='0.02',
                          contype='0', conaffinity='0')
        if s == MIRROR_SIDE and MIRROR:
            mirror_body(b, s, meshes_m)                    # tay phai = anh guong cua tay trai qua mat phang y = 0
        wb.append(b)
    if MIRROR:
        asset = root.find('asset')
        for nm in sorted(meshes_m):
            asset.append(ET.Element('mesh', name=nm + '_m', file=src_mesh_file[nm], scale='1 -1 1'))
    ct = ET.SubElement(root, 'contact')
    for s in ('l', 'r'):
        ET.SubElement(ct, 'exclude', body1=f'gripper_{s}_finger_l', body2=f'gripper_{s}_finger_r')
    ac = ET.SubElement(root, 'actuator')
    for s in ('l', 'r'):
        for k in range(6):
            ET.SubElement(ac, 'position', name=f'ur_joint_{k+1}_{s}', joint=f'ur_joint_{k+1}_{s}', kp='1500', kv='30',
                          ctrlrange=f'{-RANGE[k]} {RANGE[k]}')
        for n in ('', '_m'):
            ET.SubElement(ac, 'position', name=f'gripper_{s}_joint{n}', joint=f'gripper_{s}_joint{n}', kp='500', kv='5', ctrlrange='0 0.025')
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding='utf-8', xml_declaration=False)
    sc = os.path.join(os.path.dirname(out), 'ur_scene.xml')
    open(sc, 'w', encoding='utf-8').write('''<mujoco model="ur_scene">
  <include file="ur_dual.xml"/>
  <option timestep="0.0002" integrator="Euler" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0.5 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -0.75" rgba="0.9 0.9 0.9 1"/>
    <geom name="table" type="box" size="0.6 0.6 0.375" pos="0.4 0 -0.375" rgba="0.55 0.45 0.35 1" friction="0.8 0.005 0.0001"/>
  </worldbody>
</mujoco>
''')
    return out


if __name__ == '__main__':
    print('OK', build())
