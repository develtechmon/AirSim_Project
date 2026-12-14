#!/usr/bin/env python3
r"""
mujoco_q250.py - MuJoCo physics for ArduPilot SITL (JSON backend): your Q250 + a striker drone + balls,
                 with REAL contact (the drones / balls really touch in MuJoCo's physics), in ONE 3D window
=====================================================================================================
Version m2 (12 Dec 2026; m2 = the 5 s status line also shows the speed vs real time).
Motor + drag model = ArduPilot's own built-in model (SIM_Frame / SIM_Motor), filled with YOUR q250.json
numbers, so the Q250 flies like your FlightGear SITL runs (checked: section 4).
Simulator only - never connect this to the real drone.

1. HOW TO RUN  (Window M first; the pilot = sim_pilot.py, see its header section 1b)
------------------------------------------------------------------------------------------------------
    Once (WSL): copy this script from your Windows folder V1 (Q250_Mujoco_Hardware_Watch_Real_Hit_Fly\rpi_model_setup\V1)
    into your WSL SITL folder (again after every new version), and install MuJoCo:

    cp /mnt/c/Users/lukas/Desktop/My_Project/AirSim_Project/reinforcement_learning/drone_recovery_v8_real_hardware/Q250_Mujoco_Hardware_Watch_Real_Hit_Fly/rpi_model_setup/V1/mujoco_q250.py ~/sitl_q250_throw_x/

    python3 -m pip install mujoco

    Window M - WSL: this script (it waits for the simulators; a 3D window opens):

    cd ~/sitl_q250_throw_x

    python3 mujoco_q250.py

    Window 1 - WSL: your Q250 (instance 0 -> UDP 9002). Your normal command with "--model JSON:127.0.0.1", no FlightGear:

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model JSON:127.0.0.1 --console --custom-location=37.6188,-122.3754,5,0

    Window 1b - WSL, only for dronehitbelow: the striker (instance 1 -> UDP 9012), start AFTER Window 1:

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model JSON:127.0.0.1 -I1 --use-dir=striker --custom-location=37.6188,-122.37574,5,0

    Then Window 2 - PowerShell, folder V1 (watch_real) and Window 3 - PowerShell, folder V1:
    py .\sim_pilot.py dronehitbelow --real-contact   or   py .\sim_pilot.py ballhit   (sim_pilot.py header 1b)

    Throw one ball by hand while your Q250 hovers (another WSL window, same folder):

    python3 mujoco_q250.py throw --speed 15 --from 90 --elev -45 --mass 0.16

    | Option / command | Default | Meaning                                                              |
    |------------------|---------|----------------------------------------------------------------------|
    | --no-view        | off     | no 3D window (if it cannot open - see section 5)                     |
    | --drones 1       | 2       | your Q250 only                                                       |
    | throw --speed    | 10      | ball speed m/s                                                       |
    |   --from         | 0       | compass direction it comes FROM (deg, 0 = north, 90 = east)          |
    |   --elev         | 0       | path angle (deg, - = from below, e.g. -45)                           |
    |   --mass         | 0.06    | 0.06 = tennis ball (r 3.3 cm), 0.16 = cricket ball (r 3.6 cm)        |
    |   --off          | 0.15    | aim off-centre m: 0 = centre (a push), 0.15 = an arm (tips it)       |
    |   --dist         | 3.0     | start distance m                                                     |
    | twist X Y Z MS   | -       | same as ArduPilot SIM_TWIST on your Q250: rad/s/s body x y z, MS ms  |

2. EXPECTED RESULT
------------------------------------------------------------------------------------------------------
    | Where              | You see                                                                       |
    |--------------------|-------------------------------------------------------------------------------|
    | Window M           | "mujoco_q250 m2 | 2 drone(s) | waiting for ArduPilot on UDP 9002, 9012 ...",  |
    |                    | "Q250 connected", "STRIKER connected"; every 5 s: heights, tilts and          |
    |                    | "speed 0.98x" (MuJoCo s per real s; 0.9-1.0 = real time, lower = PC too slow) |
    |                    | each real touch: "CONTACT Q250-STRIKER: 7 ms, impulse 0.6 N s, peak 118 N ..." |
    |                    | ball: "BALL thrown: ..." then "CONTACT BALL-Q250: 6 ms, impulse 0.5 N s ..."  |
    | 3D window          | blue = your Q250, red = striker, yellow = tennis ball, dark red = cricket ball;|
    |                    | the see-through discs = prop-guard rings (they do the touching); the camera   |
    |                    | follows your Q250 (mouse: left-drag turn, right-drag move, scroll zoom)       |
    | Window 1 / 1b      | "JSON received: timestamp, imu: gyro, imu: accel_body, position, quaternion,  |
    |                    | velocity"                                                                      |
    | Pilot results      | see sim_pilot.py header section 2 (dronehitbelow --real-contact, ballhit)     |

3. OUTPUTS  (runs/mujoco/ in the folder you start it from: ~/sitl_q250_throw_x/runs/mujoco/)
------------------------------------------------------------------------------------------------------
    mujoco_<date>.csv          100 Hz: time, each drone's position (N, E, D m, from your Q250's start point),
                               roll / pitch / yaw (deg), body rates (rad/s), the last thrown ball's position
    mujoco_<date>_contacts.csv one line per real contact: time, which bodies, duration ms, impulse N s,
                               peak force N, your Q250's spin before and 50 ms after (rad/s)

4. HOW CLOSE IT IS TO YOUR FLIGHTGEAR SITL  (same ArduPilot, same parameters; SITL 12 Dec)
------------------------------------------------------------------------------------------------------
    | Test (AltHold / PosHold)        | ArduPilot built-in (q250.json)  | MuJoCo (this script)           |
    |---------------------------------|---------------------------------|--------------------------------|
    | hover motor PWM at 10 m         | 1381                            | 1381                           |
    | roll / pitch stick step (0.6 s) | 17.1 / 17.2 deg                 | 17.2 / 17.2 deg                |
    | full-stick climb 2 s            | +3.8 m                          | +3.7 m                         |
    | knock tumble-roll (SIM_TWIST)   | 17.0 rad/s, 102 deg, lost 0.61 m| 16.4 rad/s, 101 deg, lost 0.60 m|
    | knock tumble-flip               | 26.0 rad/s, 170 deg, lost 0.72 m| 25.9 rad/s, 171 deg, lost 0.77 m|
    | knock hard (10 ms)              | 23.4 rad/s, 57 deg              | 27.8 rad/s, 61 deg             |
    | knock tumble-spin               | 13.5 rad/s                      | 13.5 rad/s                     |
    Same : motor thrust curve, prop inflow, momentum drag, body drag, rotational damping, mass, inertia,
           battery 15.3 V (SIM_BATT_VOLTAGE) - formulas copied from ArduPilot SIM_Frame / SIM_Motor.
    New  : real contact. Each drone = a disc r 0.20 m, 6 cm tall (its prop-guard ring); balls 3.3 / 3.6 cm.
    Not  : ArduPilot's SIM_SHOVE / SIM_TWIST params do nothing in JSON mode (use "twist" here); no wind;
           props are not separate parts (a prop strike / broken prop is not simulated); the striker's
           downwash on your Q250 is not simulated.

5. IF THE 3D WINDOW DOES NOT OPEN IN WSL
------------------------------------------------------------------------------------------------------
    Run Window M on Windows instead (PowerShell, folder V1; once: py -m pip install mujoco):
    (12 Dec: in your WSL the window opens - this is only the fallback)

    py .\mujoco_q250.py

    and in Windows 1 / 1b use "--model JSON:172.28.0.1" (your Windows IP, as for FlightGear). Allow Python
    through the Windows firewall when it asks (UDP 9002 / 9012).
"""

import argparse
import csv
import datetime
import json
import math
import select
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

G = 9.80665
CMD_PORT = 9100                     # "throw" / "twist" commands arrive here (TCP: Windows -> WSL 127.0.0.1 works)
PORTS = [9002, 9012]                # ArduPilot JSON: instance 0 -> 9002, instance 1 -> 9012

# ---- your q250.json (identical numbers) ----
Q250 = {"mass": 0.5445, "diagonal_size": 0.25, "hoverThrOut": 0.165, "propExpo": 0.49, "spin_min": 0.15,
        "spin_max": 0.95, "maxVoltage": 16.8, "refVoltage": 15.5, "refCurrent": 7.3, "refBatRes": 0.15,
        "disc_area": 0.0507, "moment_inertia": (0.0025, 0.0028, 0.0046), "num_motors": 4}
# ---- ArduPilot SIM_Frame.h defaults for the values q250.json does not set ----
DEFAULTS = {"refSpd": 15.08, "refAngle": 45.0, "refAlt": 593.0, "pwmMin": 1000.0, "pwmMax": 2000.0,
            "slew_max": 150.0, "mdrag_coef": 0.2, "refRotRate": 120.0}
BATT_V = 15.3                       # SIM_BATT_VOLTAGE that sim_pilot sets (no capacity -> no sag)
HOME_ALT = 5.0                      # m AMSL (your --custom-location ...,5,0) - sets the air density
# X frame, ArduPilot quad_x_motors: (servo index, angle deg, yaw factor CCW = +1 / CW = -1)
X_MOTORS = [(0, 45, 1), (1, -135, 1), (2, -45, -1), (3, 135, -1)]

GUARD_R, GUARD_HALF = 0.20, 0.03    # collision disc = prop-guard ring (same as sim_pilot dronehit)
BALLS = {"BALL": (0.033, 0.06), "BALL_HEAVY": (0.036, 0.16)}   # name: (radius m, mass kg) - tennis / cricket ball
# (two fixed balls: changing a body's mass while running is not safe in MuJoCo)
SUBSTEP = 0.0005                    # s, physics step inside one ArduPilot frame (fast hits need small steps)
SPAWN = [(0.0, 0.0), (-30.0, 0.0)]  # world (east, north) m: Q250 at 0, striker 30 m west (= its location)
NAMES = ["Q250", "STRIKER"]

T1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)   # ENU <-> NED (its own inverse)
T2 = np.diag([1.0, -1.0, -1.0])                              # FLU <-> FRD (its own inverse)


def air_density(alt_amsl):
    """ArduPilot AP_Baro::get_air_density_for_alt_amsl, troposphere layer (ISA 1976)."""
    h = 6356766.0 * alt_amsl / (6356766.0 + alt_amsl)        # geometric -> geopotential
    t = 288.15 - 0.0065 * h
    fac = G / (-0.0065 * 287.26)
    return 1.225 * (t / 288.15) ** (-(fac + 1))


class Frame:
    """ArduPilot SITL Frame::init + Frame::calculate_forces + Motor::calculate_forces for one quad."""

    def __init__(self):
        m = {**DEFAULTS, **Q250}
        self.m = m
        mass = m["mass"]
        drag_force = mass * G * math.tan(math.radians(m["refAngle"]))
        cos_tilt = math.cos(math.radians(m["refAngle"]))
        airspeed_bf = m["refSpd"] * cos_tilt
        ref_thrust = mass * G / cos_tilt
        ref_rho = air_density(m["refAlt"])
        self.mdrag = m["mdrag_coef"]
        mom = cos_tilt * self.mdrag * airspeed_bf * math.sqrt(ref_thrust * ref_rho * m["disc_area"])
        if mom > drag_force:
            self.mdrag *= drag_force / mom
            self.areaCd = 0.0
        else:
            self.areaCd = (drag_force - mom) / (0.5 * ref_rho * m["refSpd"] ** 2)
        hover_thrust = mass * G
        hover_power = m["refCurrent"] * m["refVoltage"]
        v_out = 2 * hover_power / hover_thrust
        eff_disc = hover_thrust / (0.5 * ref_rho * v_out ** 2)
        self.v_max = v_out / math.sqrt(m["hoverThrOut"])
        self.eff_prop_area = eff_disc / 4
        self.true_prop_area = m["disc_area"] / 4
        self.I = np.array(m["moment_inertia"], float)
        self.pos = [np.array([math.cos(math.radians(a)) * m["diagonal_size"],
                              math.sin(math.radians(a)) * m["diagonal_size"], 0.0]) for _, a, _ in X_MOTORS]
        lo = m["pwmMin"] + m["spin_min"] * (m["pwmMax"] - m["pwmMin"])
        hi = m["pwmMin"] + m["spin_max"] * (m["pwmMax"] - m["pwmMin"])
        self.pwm_lo, self.pwm_rng = lo, hi - lo
        self.last_cmd = [0.0] * 4
        self.rho = air_density(HOME_ALT)

    def forces(self, pwm, vel_air_bf, gyro, dt):
        """Body-frame (FRD) force N and torque N m from the 4 PWM values (1000..2000)."""
        m = self.m
        vscale = BATT_V / m["maxVoltage"]
        tv = np.array([0.0, 0.0, -1.0])
        thrust_sum, torque_sum = np.zeros(3), np.zeros(3)
        md_fac = self.mdrag * math.sqrt(self.rho * self.true_prop_area)
        for i, (servo, _, yawf) in enumerate(X_MOTORS):
            cmd = min(1.0, max(0.0, (pwm[servo] - self.pwm_lo) / self.pwm_rng))
            step = m["slew_max"] * dt
            cmd = min(self.last_cmd[i] + step, max(self.last_cmd[i] - step, cmd))
            self.last_cmd[i] = cmd
            mv = vel_air_bf - np.cross(self.pos[i], gyro)
            v_in = max(0.0, -(np.dot(mv, tv) * tv)[2])     # ArduPilot: -motor_vel.projected(thrust_vector).z
            v_out = vscale * self.v_max * math.sqrt((1 - m["propExpo"]) * cmd + m["propExpo"] * cmd * cmd)
            t = 0.5 * self.rho * self.eff_prop_area * (v_out * v_out - v_in * v_in)
            rotor_torque = tv * yawf * cmd * (0.05 * m["diagonal_size"] * t) * -1.0
            thr = tv * t
            st = math.sqrt(abs(thr[2]))
            thr = thr - md_fac * np.array([mv[0] * st, mv[1] * st, mv[2] * st])
            torque_sum += np.cross(self.pos[i], thr) + rotor_torque
            thrust_sum += thr
        drag = self.areaCd * 0.5 * self.rho * vel_air_bf * np.abs(vel_air_bf)
        thrust_sum -= drag
        # ArduPilot: rot_accel -= gyro * radians(400) / refRotRate  ->  as a torque
        torque_sum -= self.I * gyro * math.radians(400.0) / m["refRotRate"]
        return thrust_sum, torque_sum


def build_xml(n_drones):
    def drone(i, rgba):
        e, n = SPAWN[i]
        arms = "".join(
            f'<geom type="capsule" fromto="0 0 0 {0.125 * math.cos(math.radians(a)):.4f} '
            f'{-0.125 * math.sin(math.radians(a)):.4f} 0" size="0.008" rgba="0.15 0.15 0.15 1" '
            f'contype="0" conaffinity="0" mass="0"/>'
            f'<geom type="cylinder" pos="{0.125 * math.cos(math.radians(a)):.4f} '
            f'{-0.125 * math.sin(math.radians(a)):.4f} 0.012" size="0.068 0.002" rgba="{rgba} 0.35" '
            f'contype="0" conaffinity="0" mass="0"/>' for _, a, _ in X_MOTORS)
        ix, iy, iz = Q250["moment_inertia"]
        return (f'<body name="{NAMES[i]}" pos="{e} {n} {GUARD_HALF + 0.001}">'
                f'<freejoint name="{NAMES[i]}_j"/>'
                f'<inertial pos="0 0 0" mass="{Q250["mass"]}" diaginertia="{ix} {iy} {iz}"/>'
                f'<geom name="{NAMES[i]}_disc" type="cylinder" size="{GUARD_R} {GUARD_HALF}" '
                f'rgba="{rgba} 0.18" friction="0.3 0.005 0.0001" mass="0"/>'
                f'<geom type="box" size="0.05 0.03 0.02" rgba="{rgba} 1" contype="0" conaffinity="0" mass="0"/>'
                f'<geom type="box" pos="0.06 0 0" size="0.012 0.012 0.012" rgba="1 1 1 1" contype="0" '
                f'conaffinity="0" mass="0"/>{arms}</body>')
    bodies = drone(0, "0.1 0.35 0.9") + (drone(1, "0.9 0.15 0.1") if n_drones > 1 else "")
    balls = "".join(
        f'<body name="{nm}" pos="{5 + 2 * k} -5 {r}"><freejoint name="{nm}_j"/>'
        f'<geom name="{nm}_g" type="sphere" size="{r}" mass="{mass}" rgba="{"1 0.9 0.1" if k == 0 else "0.7 0.1 0.1"} 1" '
        f'friction="0.4 0.005 0.0001"/></body>' for k, (nm, (r, mass)) in enumerate(BALLS.items()))
    return f"""<mujoco model="q250_hits">
  <option timestep="{SUBSTEP}" gravity="0 0 {-G}" integrator="implicitfast"/>
  <default><geom solref="0.004 0.5" solimp="0.95 0.99 0.001" condim="3"/></default>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.75 0.95" rgb2="0.95 0.97 1" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".35 .45 .3" rgb2=".42 .52 .36" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40"/>
  </asset>
  <worldbody>
    <light pos="0 0 30" dir="0 0 -1" directional="true"/>
    <geom name="ground" type="plane" size="200 200 0.1" material="grid" friction="0.8 0.005 0.0001"/>
    {bodies}
    {balls}
  </worldbody>
</mujoco>"""


def quat_from_R(R):
    """Rotation matrix -> quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]


def euler_deg(R):
    """NED/FRD rotation matrix -> roll, pitch, yaw (deg), ArduPilot convention."""
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    return (math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(pitch),
            math.degrees(math.atan2(R[1, 0], R[0, 0])))


def send_cmd(c):
    """one command line over TCP to the running mujoco_q250.py"""
    with socket.create_connection(("127.0.0.1", CMD_PORT), timeout=3) as s:
        s.sendall((json.dumps(c) + "\n").encode())


def send_throw(a):
    send_cmd({"cmd": "throw", "speed": a.speed, "from": a.frm, "elev": a.elev, "mass": a.mass,
              "dist": a.dist, "off": a.off})
    print(f"sent: ball {a.mass * 1000:.0f} g at {a.speed:.1f} m/s from {a.frm:.0f} deg, path {a.elev:+.0f} deg, "
          f"{a.dist:.1f} m away, aimed {a.off * 100:.0f} cm off-centre")


def main(a):
    import mujoco
    nd = a.drones
    model = mujoco.MjModel.from_xml_string(build_xml(nd))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = [model.body(NAMES[i]).id for i in range(nd)]
    ball_bid = model.body("BALL").id                            # the CSV logs the last thrown ball
    qadr = [model.jnt_qposadr[model.joint(f"{NAMES[i]}_j").id] for i in range(nd)]
    vadr = [model.jnt_dofadr[model.joint(f"{NAMES[i]}_j").id] for i in range(nd)]
    ball_ids = {nm: (model.body(nm).id, model.jnt_qposadr[model.joint(f"{nm}_j").id],
                     model.jnt_dofadr[model.joint(f"{nm}_j").id]) for nm in BALLS}
    geom_owner = {model.geom(f"{NAMES[i]}_disc").id: NAMES[i] for i in range(nd)}
    for nm in BALLS:
        geom_owner[model.geom(f"{nm}_g").id] = nm
    origin = [data.xpos[b].copy() for b in bid]
    frames = [Frame() for _ in range(nd)]
    v_prev = [np.zeros(3) for _ in range(nd)]

    socks = []
    for i in range(nd):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", PORTS[i]))
        s.setblocking(False)
        socks.append(s)
    cmd = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cmd.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        cmd.bind(("0.0.0.0", CMD_PORT))
        cmd.listen(4)
        cmd.setblocking(False)
        listen = [cmd]
    except OSError:
        print(f"WARNING: port {CMD_PORT} is busy (another mujoco_q250.py still running?) - throw / twist commands OFF")
        listen = []
    addr = [None] * nd
    last_seen = [0.0] * nd
    last_count = [-1] * nd
    pwm = [[1000] * 16 for _ in range(nd)]
    reply = [None] * nd

    out = Path("runs") / "mujoco"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fcsv = open(out / f"mujoco_{stamp}.csv", "w", newline="")
    wcsv = csv.writer(fcsv)
    head = ["t"]
    for n in NAMES[:nd]:
        head += [f"{n}_{k}" for k in ("N", "E", "D", "roll", "pitch", "yaw", "p", "q", "r")]
    wcsv.writerow(head + ["ball_N", "ball_E", "ball_D"])
    ccsv_f = open(out / f"mujoco_{stamp}_contacts.csv", "w", newline="")
    ccsv = csv.writer(ccsv_f)
    ccsv.writerow(["t_start", "bodies", "duration_ms", "impulse_Ns", "peak_force_N", "q250_rate_before",
                   "q250_rate_after_50ms"])
    print(f"mujoco_q250 m2 | {nd} drone(s) | waiting for ArduPilot on UDP {', '.join(map(str, PORTS[:nd]))} | "
          f"throw commands on {CMD_PORT}")
    print(f"logging to {out / ('mujoco_' + stamp + '.csv')}")

    viewer = None
    if not a.no_view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = bid[0]
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -12, 135

    contacts = {}           # pair -> [t0, impulse, peak, rate_before]
    twist = {"v": np.zeros(3), "until": -1.0}   # like ArduPilot SIM_TWIST (rad/s/s, body FRD), Q250 only
    state = {"ball": ball_bid}                   # the last thrown ball (logged in the CSV)
    pending_after = []      # (t_due, row)
    t_log = t_print = 0.0
    t_view = time.time()
    speed_ref = [None, 0.0]                        # m2: wall clock / MuJoCo time at the last status line
    force6 = np.zeros(6)

    def rate_of(i):
        return float(np.linalg.norm(data.qvel[vadr[i] + 3:vadr[i] + 6]))

    def do_throw(c):
        tgt = data.xpos[bid[0]].copy()
        az, el = math.radians(c["from"]), math.radians(c["elev"])
        # 'from' is the compass direction the ball comes FROM; elev < 0 = it comes from below
        d = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])   # ENU: el<0 -> start below
        side = np.array([math.cos(az), -math.sin(az), 0.0])     # horizontal, across the ball's path
        tgt = tgt + side * c.get("off", 0.0)                    # aim off-centre: at an arm / guard
        start = tgt + d * c["dist"]
        nm = min(BALLS, key=lambda k: abs(BALLS[k][1] - c["mass"]))   # the ready-made ball nearest that mass
        b_id, ball_q, ball_v = ball_ids[nm]
        start[2] = max(start[2], BALLS[nm][0] + 0.01)
        travel = np.linalg.norm(tgt - start)
        tt = travel / c["speed"]
        v = (tgt - start) / tt
        v[2] += 0.5 * G * tt                                    # aim up to make up for the drop
        data.qpos[ball_q:ball_q + 3] = start
        data.qpos[ball_q + 3:ball_q + 7] = [1, 0, 0, 0]
        data.qvel[ball_v:ball_v + 3] = v
        data.qvel[ball_v + 3:ball_v + 6] = 0
        state["ball"] = b_id
        print(f"{data.time:8.2f}s  BALL thrown: {BALLS[nm][1] * 1000:.0f} g, {c['speed']:.1f} m/s, from {c['from']:.0f} deg, "
              f"path {c['elev']:+.0f} deg, {c.get('off', 0.0) * 100:.0f} cm off-centre - your Q250 is NOT told")

    while True:
        # 1. wait until every drone that is talking has sent its next frame
        got = [False] * nd
        t_wait = time.time()
        while True:
            r, _, _ = select.select(socks + listen, [], [], 0.05)
            for s in r:
                if s is cmd:
                    try:
                        conn, _ = cmd.accept()
                        conn.settimeout(1.0)
                        buf = b""
                        while not buf.endswith(b"\n"):
                            chunk = conn.recv(2048)
                            if not chunk:
                                break
                            buf += chunk
                        conn.close()
                        c = json.loads(buf.decode())
                        if c.get("cmd") == "throw":
                            do_throw(c)
                        elif c.get("cmd") == "twist":
                            twist["v"] = np.array([c["x"], c["y"], c["z"]], float)
                            twist["until"] = data.time + c["ms"] / 1000.0
                            print(f"{data.time:8.2f}s  TWIST {c['x']:.0f} {c['y']:.0f} {c['z']:.0f} rad/s/s for {c['ms']:.0f} ms")
                    except (ValueError, OSError):
                        pass
                    continue
                i = socks.index(s)
                while True:
                    try:
                        pkt, ad = s.recvfrom(2048)
                    except BlockingIOError:
                        break
                    if len(pkt) < 8:
                        continue
                    magic, frate, fcount = struct.unpack("<HHI", pkt[:8])
                    if magic not in (18458, 29569):
                        continue
                    nch = 16 if magic == 18458 else 32
                    vals = struct.unpack(f"<{nch}H", pkt[8:8 + 2 * nch])
                    if addr[i] is None:
                        print(f"{NAMES[i]} connected (ArduPilot {ad[0]}:{ad[1]})")
                    addr[i] = ad
                    last_seen[i] = time.time()
                    if fcount == last_count[i] and reply[i] is not None:
                        s.sendto(reply[i], ad)                  # resend: ArduPilot repeated an old frame
                        continue
                    last_count[i] = fcount
                    pwm[i] = list(vals[:16])
                    frame_rate = max(50, frate)
                    got[i] = True
            talking = [i for i in range(nd) if addr[i] is not None and time.time() - last_seen[i] < 2.0]
            if talking and all(got[i] for i in talking):
                break
            if viewer is not None and time.time() - t_view > 0.03:
                viewer.sync()
                t_view = time.time()
            if time.time() - t_wait > 5 and not talking:
                t_wait = time.time()
        dt = 1.0 / frame_rate
        # 2. motor + drag forces for each drone (ArduPilot's model), held for this frame
        for i in talking:
            R = data.xmat[bid[i]].reshape(3, 3)
            Rn = T1 @ R @ T2
            v_ned = T1 @ data.qvel[vadr[i]:vadr[i] + 3]
            gyro = T2 @ data.qvel[vadr[i] + 3:vadr[i] + 6]
            f_b, t_b = frames[i].forces(pwm[i], Rn.T @ v_ned, gyro, dt)
            data.xfrc_applied[bid[i], 0:3] = R @ (T2 @ f_b)
            data.xfrc_applied[bid[i], 3:6] = R @ (T2 @ t_b)
        for i in range(nd):
            if i not in talking:
                data.xfrc_applied[bid[i]] = 0
        # 3. step the physics (small steps, real contact)
        nsub = max(1, int(round(dt / SUBSTEP)))
        model.opt.timestep = dt / nsub
        base_t = data.xfrc_applied[bid[0], 3:6].copy()
        for _ in range(nsub):
            if data.time < twist["until"]:                              # SIM_TWIST: rot_accel += twist, timed
                R0 = data.xmat[bid[0]].reshape(3, 3)                    # to the substep (0.5 ms)
                data.xfrc_applied[bid[0], 3:6] = base_t + R0 @ (T2 @ (frames[0].I * twist["v"]))
            else:
                data.xfrc_applied[bid[0], 3:6] = base_t
            mujoco.mj_step(model, data)
            seen = set()
            for k in range(data.ncon):
                ct = data.contact[k]
                a1, a2 = geom_owner.get(ct.geom1), geom_owner.get(ct.geom2)
                if a1 is None or a2 is None:
                    continue
                pair = "-".join(sorted((a1, a2)))
                mujoco.mj_contactForce(model, data, k, force6)
                fn = abs(force6[0])
                seen.add(pair)
                st = contacts.setdefault(pair, [data.time, 0.0, 0.0, rate_of(0)])
                st[1] += fn * model.opt.timestep
                st[2] = max(st[2], fn)
            for pair in [p for p in contacts if p not in seen]:
                t0, imp, peak, rb = contacts.pop(pair)
                dur = (data.time - t0) * 1000
                print(f"{data.time:8.2f}s  CONTACT {pair}: {dur:.0f} ms, impulse {imp:.3f} N s, peak {peak:.0f} N, "
                      f"Q250 spin before {rb:.1f} rad/s")
                pending_after.append((data.time + 0.05, [round(t0, 3), pair, round(dur, 1), round(imp, 4),
                                                         round(peak, 1), round(rb, 2)]))
        for item in [p for p in pending_after if data.time >= p[0]]:
            pending_after.remove(item)
            ccsv.writerow(item[1] + [round(rate_of(0), 2)])
            ccsv_f.flush()
        # 4. send each drone its state (ArduPilot NED / FRD)
        for i in talking:
            R = data.xmat[bid[i]].reshape(3, 3)
            Rn = T1 @ R @ T2
            v_enu = data.qvel[vadr[i]:vadr[i] + 3].copy()
            acc_enu = (v_enu - v_prev[i]) / dt + np.array([0.0, 0.0, G])   # specific force
            v_prev[i] = v_enu
            pos = T1 @ (data.xpos[bid[i]] - origin[i])
            msg = {"timestamp": data.time,
                   "imu": {"gyro": list(T2 @ data.qvel[vadr[i] + 3:vadr[i] + 6]),
                           "accel_body": list(T2 @ (R.T @ acc_enu))},
                   "position": list(pos), "quaternion": quat_from_R(Rn), "velocity": list(T1 @ v_enu)}
            reply[i] = ("\n" + json.dumps(msg, separators=(",", ":")) + "\n").encode()   # ArduPilot needs "key":[ (no spaces)
            socks[i].sendto(reply[i], addr[i])
        # 5. log, print, view
        if data.time - t_log >= 0.01:
            t_log = data.time
            row = [round(data.time, 3)]
            for i in range(nd):
                Rn = T1 @ data.xmat[bid[i]].reshape(3, 3) @ T2
                p = T1 @ (data.xpos[bid[i]] - origin[0])
                row += [round(x, 3) for x in p] + [round(x, 1) for x in euler_deg(Rn)] + \
                       [round(x, 2) for x in T2 @ data.qvel[vadr[i] + 3:vadr[i] + 6]]
            row += [round(x, 3) for x in T1 @ (data.xpos[state["ball"]] - origin[0])]
            wcsv.writerow(row)
        if data.time - t_print >= 5.0:
            t_print = data.time
            parts = []
            for i in talking:
                Rn = T1 @ data.xmat[bid[i]].reshape(3, 3) @ T2
                rl, pt, _ = euler_deg(Rn)
                parts.append(f"{NAMES[i]} h {data.xpos[bid[i]][2] - origin[i][2]:5.1f} m tilt "
                             f"{math.degrees(math.acos(max(-1, min(1, Rn[2, 2])))):4.0f} deg")
            now = time.time()                                  # m2: MuJoCo seconds per real second (1.00x = real time)
            spd = "" if speed_ref[0] is None else \
                f" | speed {(data.time - speed_ref[1]) / max(1e-6, now - speed_ref[0]):.2f}x"
            speed_ref[:] = [now, data.time]
            print(f"{data.time:8.2f}s  " + " | ".join(parts) + spd)
            fcsv.flush()
        if viewer is not None and time.time() - t_view > 0.02:
            if not viewer.is_running():
                break
            viewer.sync()
            t_view = time.time()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MuJoCo physics for ArduPilot SITL with real contact (see header)")
    sub = ap.add_subparsers(dest="what")
    th = sub.add_parser("throw", help="throw a ball at your Q250 (while mujoco_q250.py is running)")
    th.add_argument("--speed", type=float, default=10.0)
    th.add_argument("--from", dest="frm", type=float, default=0.0, help="deg, compass direction it comes from")
    th.add_argument("--elev", type=float, default=0.0, help="deg, path angle (- = from below)")
    th.add_argument("--mass", type=float, default=0.06, help="kg: 0.06 = tennis ball, 0.16 = cricket ball")
    th.add_argument("--dist", type=float, default=3.0, help="m, start distance")
    th.add_argument("--off", type=float, default=0.15, help="m, aim off-centre (0.15 = at an arm)")
    tw = sub.add_parser("twist", help="like ArduPilot SIM_TWIST on your Q250: rad/s/s body x y z for ms")
    for k in ("x", "y", "z", "ms"):
        tw.add_argument(k, type=float)
    ap.add_argument("--drones", type=int, default=2, choices=[1, 2])
    ap.add_argument("--no-view", action="store_true")
    args = ap.parse_args()
    if args.what == "throw":
        send_throw(args)
    elif args.what == "twist":
        send_cmd({"cmd": "twist", "x": args.x, "y": args.y, "z": args.z, "ms": args.ms})
        print(f"sent: twist {args.x:.0f} {args.y:.0f} {args.z:.0f} rad/s/s for {args.ms:.0f} ms")
    else:
        main(args)
