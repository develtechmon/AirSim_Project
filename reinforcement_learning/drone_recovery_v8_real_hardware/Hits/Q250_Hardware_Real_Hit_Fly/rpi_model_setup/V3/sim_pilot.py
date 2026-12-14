r"""
sim_pilot.py - SIMULATOR ONLY: plays YOUR radio (switches, sticks) and the thrower, so throw_real.py,
hit_real.py and watch_real.py can be checked in SITL exactly as they will fly - before the real drone
=====================================================================================================
These are the same pilot steps I used for the 12 Nov 2026 checks ("Q250 Recovery Option B" guide, section 7).
Never connect it to the real drone: it sends RC overrides and SIM_ parameters (the real FC has no SIM_ params).

1. HOW TO RUN  (3 windows; SITL running as in the Throw & Fly guide B3)
------------------------------------------------------------------------------------------------------
    Window 1 - WSL: the simulator (MAVProxy holds port 5760; the script uses 5762, this pilot 5763):

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model x:@ROMFS/models/q250.json --console --custom-location=37.6188,-122.3754,5,0 -A "--fg 172.28.0.1"

    Window 2 - PowerShell, folder Q250_Hardware_Throw_Fly: the script under test, wait for "READY TO USE" / "Pi READY":

    py .\throw_real.py --conn tcp:127.0.0.1:5762 --baud 115200

    py .\hit_real.py --conn tcp:127.0.0.1:5762 --baud 115200

    py .\watch_real.py --watch on --conn tcp:127.0.0.1:5762 --baud 115200      (w1: or --watch listen)

    Window 3 - PowerShell, same folder: the pilot (one of these):

    py .\sim_pilot.py field                          (throw_real: cancel, re-arm, gentle throw, take-over)

    py .\sim_pilot.py gentle                         (throw_real: throw like your throws 1-5, ~5 rad/s)

    py .\sim_pilot.py flip                           (throw_real: fast flip like throw 6, ~15.6 rad/s)

    py .\sim_pilot.py hits                           (hit_real b: hover 10 m, CH13 / CH12 / CH11, low test, take-over)

    py .\sim_pilot.py hits --level medium            (hit_real d: presses the RIGHT button CH15 first, then the same hits)

    py .\sim_pilot.py safety                         (throw_real g: the 14 Nov fly-away case - must stay on the ground)

    py .\sim_pilot.py hitsafety                      (hit_real c: breaks the thrust switch / a limit on purpose
                                                      before a hit - guard B must repair it; run this before the field)

    py .\sim_pilot.py watch                          (watch_real w1: hover 20 m, normal flying, knocks from
                                                      OUTSIDE (no button), a button hit, take-over, a low knock)

    py .\sim_pilot.py watchhard                      (watch_real w1: hover 10 m, 5 HARD hits from outside, the size
                                                      of your 6 Dec button hits: spin, roll, pitch, bird, upside-down flip)

    py .\sim_pilot.py dronehit                       (watch_real w1, 11 Dec: a SECOND simulated Q250 flies into yours
                                                      5 times at 2-8 m/s - needs Window 1b below)

    py .\sim_pilot.py dronehitbelow                  (watch_real w1, 12 Dec: the second Q250 climbs INTO yours from
                                                      BELOW, 9 times at 2-8 m/s, 0 / 15 / 30 cm off-centre - Window 1b)

    dronehit / dronehitbelow ONLY - Window 1b, a second WSL window: the STRIKER = a 2nd simulator, 30 m west of your Q250.
    -I1 puts its ports at 5770 / 5772 / 5773 (and FlightGear port 5513). Start it AFTER Window 1 (starting Window 1 closes
    every other simulator):

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model x:@ROMFS/models/q250.json -I1 --use-dir=striker --custom-location=37.6188,-122.37574,5,0 -A "--fg 172.28.0.1"

    (the same folder and model as Window 1; only -I1, --use-dir=striker and the longitude change.) Then Window 2
    (watch_real on 5762) and Window 3 (this pilot).

1b. REAL CONTACT WITH MUJOCO  (12 Dec: the drones / balls REALLY touch; mujoco_q250.py, same folder as this script)
------------------------------------------------------------------------------------------------------
    Once (WSL): copy mujoco_q250.py from your Windows folder V1 (Q250_Mujoco_Hardware_Watch_Real_Hit_Fly\rpi_model_setup\V1)
    into your WSL SITL folder (again after every new version) and install MuJoCo:

    cp /mnt/c/Users/lukas/Desktop/My_Project/AirSim_Project/reinforcement_learning/drone_recovery_v8_real_hardware/Q250_Mujoco_Hardware_Watch_Real_Hit_Fly/rpi_model_setup/V1/mujoco_q250.py ~/sitl_q250_throw_x/

    python3 -m pip install mujoco

    Window M - WSL, FIRST. A 3D window opens (blue = your Q250, red = striker):

    cd ~/sitl_q250_throw_x

    python3 mujoco_q250.py

    Window 1 - WSL, your SITL folder: the same as above but "--model JSON:127.0.0.1" and no FlightGear:

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model JSON:127.0.0.1 --console --custom-location=37.6188,-122.3754,5,0

    Window 1b - WSL (dronehitbelow only, start after Window 1):

    cd ~/sitl_q250_throw_x

    sim_vehicle.py -v ArduCopter -f X --model JSON:127.0.0.1 -I1 --use-dir=striker --custom-location=37.6188,-122.37574,5,0

    Window 2 - PowerShell, folder V1: watch_real as above. Window 3 - PowerShell, folder V1: the pilot:

    py .\sim_pilot.py dronehitbelow --real-contact     (the striker climbs into your Q250 9 times; MuJoCo makes the touch)

    py .\sim_pilot.py ballhit                          (5 balls thrown at your hovering Q250; no Window 1b needed)

    First it sets YOUR drone's values in the SIMULATOR only (printed): FLTMODE1-6, FLTMODE_CH 8, RC9_OPTION 154,
    MOT_SPIN_ARM 0, MOT_SPOOL_TIME 0.25, RC5_OPTION 0, RC7_OPTION 81, SIM_BATT_VOLTAGE 15.3, SIM_IMU_POS_Z 0.02
    (sensor 2 cm off). "safety" (14 Nov) also sets GUID_OPTIONS 8 on purpose and puts it back to 0 at the end.

2. EXPECTED RESULT  (pilot window; the script window shows the script's own lines - see the guide, section 7)
------------------------------------------------------------------------------------------------------
    | Command | Pilot window ends with                                    | Pass when                        |
    |---------|-----------------------------------------------------------|----------------------------------|
    | field   | A after cancel: disarmed ALT_HOLD                         | all 4 parts as written; script:  |
    |         | B after CH5 OFF: disarmed ALT_HOLD (READY held 30 s)      | 2x "CH5 OFF - cancelled",        |
    |         | C GUIDED hold lasted 10.1 s / after landing: disarmed     | Throw 1 ... recovered -> GUIDED, |
    |         | D 6 s in PosHold ... height 2.26-2.31 m, mode POSHOLD     | "[stop] you changed the mode to  |
    |         | D after you landed it: disarmed POSHOLD                   | POSHOLD"                         |
    | gentle  | GUIDED hold lasted 10.1 s / after landing: disarmed       | script: "0.02 g < limit 0.41 g at|
    |         |                                                           | spin 4.3", Throw 1 ... caught    |
    |         |                                                           | 0.70 s, lowest about +1.3 m      |
    | flip    | GUIDED hold lasted 10.1 s / after landing: disarmed       | script: "0.60 g < limit 1.12 g at|
    |         |                                                           | spin 15.8", Throw 1 ... caught   |
    |         |                                                           | 0.70 s, lowest about +1.8 m      |
    | safety  | S1 result: highest +0.00 m (switch left ON = 14 Nov)      | script (throw_real g): "[fix]    |
    |         | S2 result: highest +0.00 m (switch ON during READY)       | thrust switch ... read back",    |
    |         | S3 result: highest below 1 m, disarmed after < 1 s        | "[watchdog] ... DISARMED".       |
    |         |                                                           | Version f: +14 to +19 m each     |
    | hits    | after CH13 / CH12 / CH11 (hover 10 m, level easy): mode   | script: 3x "RECOVERED" (or       |
    |         | POSHOLD, lowest ~4-7 m (13 Nov: lost 3.1-6.0 m)           | "rescued"), "back to you in      |
    |         | LOW test at 6 m: mode POSHOLD (refused)                   | POSHOLD", REFUSED at 6 m,        |
    |         | after take-over (CH13 spin): mode POSHOLD                 | "you took over", never above 15 m|
    | watch   | W1 / W2 (normal flying, gust, nudge): NO take-over        | --watch on: 4x "Watch N | IMPACT |
    | (--watch| W3 ball-roll / ball-pitch: NO take-over (short spike)     | ... recovered | back YES", "would|
    |  on)    | W3 ball-yaw / bird / hard / snag: "the watch TOOK OVER    | have noticed button hit", "you   |
    |         |  and handed back", lost 0.2 - 1.0 m                       | took over", "NOT acting: height  |
    |         | W6 knock-low at 6 m: NO take-over                         | 5.8 m < 8 m" (SITL 10 Dec)       |
    | watch-  | hover 10 m: 5x "the watch TOOK OVER and handed back",     | --watch on: 5x "Watch N | IMPACT |
    |  hard   | lost 0.1-2.3 m, lowest 8.1 m, tilt up to 168 deg          | ... RECOVERED | back YES" (SITL  |
    |         | (--watch listen: 5x NO take-over, lost 0.0-2.8 m)         | 10 Dec)                          |
    | drone-  | 5x "TOUCH: closing ... m/s, impulse ... N s" and "your    | --watch on: glance-3 -> "Watch 1 |
    |  hit    | Q250 really did: peak spin ..." - side-2 / edge-high-3:   | IMPACT yaw rate ... RECOVERED |  |
    |         | push only; glance-3: yaw ~9 rad/s -> the watch TOOK OVER; | back YES"; edge-low-5 / hard-8:  |
    |         | edge-low-5 / hard-8: 7-10 rad/s for 1-2 readings = short  | "short spike"; lost <= 0.2 m     |
    |         | spike. Lost <= 0.2 m (SITL 11 Dec, 10 ms contact)         | (SITL 11 Dec)                    |
    | drone-  | 9x "TOUCH: closing ... m/s" (closing 2.0 / 2.9 / 4.7 /    | --watch on: 7x "Watch N | IMPACT |
    |  hit-   | 6.3 / 7.0 m/s). below-centre-2: push up only, NO take-over| roll/pitch rate ... back YES"    |
    |  below  | below-arm-3: on the edge (tilt 24-36 deg, may or may not  | (below-arm-3 to below-edge-8),   |
    |         | take over). 5, 7, 8 m/s: "the watch TOOK OVER and handed  | 0 MISSED, 0 "back to GUIDED";    |
    |         | back", tilt 42-150 deg, lost 0.0-0.6 m. --watch listen:   | lost <= 0.7 m (SITL 12 Dec)      |
    |         | NO take-over, tilt 11-132 deg, lost 0.0-0.4 m             |                                  |
    |         | Striker ONLY gets WPNAV_SPEED_UP 1000, WPNAV_ACCEL_Z 500, |                                  |
    |         | WPNAV_SPEED_DN 300 (printed "climb limits"); your Q250's  |                                  |
    |         | values unchanged                                          |                                  |
    | drone-  | MuJoCo: 9x "TOUCH: the drones touched in MuJoCo"; Window M| --watch on: 4-7x "Watch N |      |
    | hitbelow| "CONTACT Q250-STRIKER ...". centre-2 / arm-3: NO take-over| IMPACT ... RECOVERED", always    |
    | --real- | (tilt 5-28 deg). arm-5 / arm-7 / arm-8: "the watch TOOK   | arm-5 / arm-7 / arm-8; 0 MISSED; |
    | contact | OVER" (tilt 68-157 deg). edge-3/5/7/8 (30 cm = the guard's| one CONTACT event per pass (no   |
    |         | rim) VARY: solid hit 34-89 deg -> takes over, glancing    | 2nd hit); striker lands 12 m     |
    |         | 18-39 deg -> may not. Lost 0.0-0.5 m. w2 (12 Dec): the    | west of your Q250 (SITL + MuJoCo |
    |         | striker WAITS 10 m BELOW your Q250 and slides under the   | 12 Dec: 2 runs w1, 1 run w2)     |
    |         | next spot: ~20 s per pass, the 9 hits take ~3 min (w1:    |                                  |
    |         | ~60 s per pass, ~8 min). After a fast hit it flies 3-11 m |                                  |
    |         | up PAST your Q250 - it moves 3 m out sideways before it   |                                  |
    |         | comes down. --watch listen (w1 run): NO take-over, tilt   |                                  |
    |         | 5-136 deg, lost 0.0-0.7 m                                 |                                  |
    | ballhit | MuJoCo: 5x "CONTACT BALL-Q250" / "BALL_HEAVY-Q250" 6-7 ms,| --watch on: 4x "Watch N | IMPACT |
    |         | 0.47-1.62 N s. tennis-side-10: NO take-over (12 deg);     | ... RECOVERED"; 5 contacts       |
    |         | tennis-side-20 / tennis-below-15 / cricket-side-15 /      | (SITL + MuJoCo 12 Dec)           |
    |         | cricket-below-20: "the watch TOOK OVER and handed back",  |                                  |
    |         | tilt 10-120 deg, lost 0.0-0.1 m. --watch listen: NO take- |                                  |
    |         | over, tilt 13-129 deg, lost 0.0-0.3 m                     |                                  |

3. OUTPUTS
------------------------------------------------------------------------------------------------------
    The script under test saves its normal files (runs/throw_real/, runs/hit_real/ or runs/watch_real/).
    dronehit / dronehitbelow also save runs/sim_pilot/dronehit_<date>.csv / dronehitbelow_<date>.csv: one line per pass - closing speed, impulse, the bump
    your Q250 got (push m/s, spin rad/s body x / y / z), what it really did (peak spin, peak tilt), took over?, lost
    (dronehitbelow also: extra_touches = how many more times it touched in the next 1 s).
    --real-contact: the closing / impulse / push columns are empty (nan) - the REAL numbers are in mujoco_q250.py's
    runs/mujoco/mujoco_<date>_contacts.csv. ballhit saves runs/sim_pilot/ballhit_<date>.csv: one line per ball - speed,
    direction, mass, aim, peak spin, peak tilt, took over?, lost.
"""

import argparse
import csv
import datetime
import json
import math
import os
import time
from pathlib import Path

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil

ALTHOLD, POSHOLD = 1300, 1425          # CH8 positions for FLTMODE2 (AltHold) and FLTMODE3 (PosHold)
YOUR_VALUES = {"FLTMODE1": 0, "FLTMODE2": 2, "FLTMODE3": 16, "FLTMODE4": 0, "FLTMODE5": 6, "FLTMODE6": 5,
               "FLTMODE_CH": 8, "RC9_OPTION": 154, "MOT_SPIN_ARM": 0, "MOT_SPOOL_TIME": 0.25, "RC5_OPTION": 0,
               "SIM_BATT_VOLTAGE": 15.3, "SIM_IMU_POS_Z": 0.02, "RC7_OPTION": 81}
# w1 (9 Dec 2026): a knock FROM OUTSIDE while it hovers - nobody presses a button (watch_real.py's watch must notice).
# twist = spin push (rad/s^2, body x roll / y pitch / z yaw) for twist ms; shove = push (m/s^2, body x fwd / y right /
# z down) for shove ms. Calibrated in SITL 9 Dec: a sharp knock (10-20 ms) = peak rate ~ twist x ms / 1000 x 0.85.
KNOCKS = {"gust":       ((0, 0, 0), 0, (6, 0, 0), 400),         # side push, no spin: peak 0      -> must NOT trigger
          "nudge":      ((150, 0, 0), 100, (0, 0, 0), 0),       # small tap: peak ~1 rad/s        -> must NOT trigger
          "ball-roll":  ((2000, 0, 0), 10, (0, 0, 0), 0),       # ball on a side arm: ~17 rad/s, ArduPilot levels it
          "ball-pitch": ((0, 2000, 0), 10, (0, 0, 0), 0),       #   in ~40 ms -> 'short spike' only, NOT an IMPACT
          "ball-yaw":   ((0, 0, 1000), 20, (0, 0, 0), 0),       # ball on a prop guard: ~20 rad/s -> IMPACT
          "bird":       ((1200, 900, 500), 15, (0, 0, 0), 0),   # all 3 axes: ~19 + 7 rad/s       -> IMPACT
          "hard":       ((3000, 0, 0), 10, (0, 0, 0), 0),       # hard knock: ~26 rad/s, 68 deg   -> IMPACT
          "snag":       ((0, -1500, 0), 20, (0, 0, 15), 300),   # line snag: nose up + pulled down -> IMPACT
          "knock-low":  ((3000, 0, 0), 10, (0, 0, 0), 0),       # hard knock at 6 m (too low)     -> noticed, NOT acting
          # w1 (10 Dec): HARD hits for "watchhard" - a push that LASTS 300 ms tumbles the drone like your button hits
          # (SITL 10 Dec, ArduPilot alone: 500 -> 12.5 rad/s 79 deg, 800 -> 31.5 rad/s 179 deg = upside down)
          "tumble-roll":  ((650, 0, 0), 300, (0, 0, 0), 0),     # rolls over hard                -> IMPACT
          "tumble-pitch": ((0, 650, 0), 300, (0, 0, 0), 0),     # pitches over hard              -> IMPACT
          "tumble-spin":  ((0, 0, 60), 300, (0, 0, 0), 0),      # flat spin                      -> IMPACT
          "tumble-bird":  ((400, 320, 120), 300, (0, 0, 0), 0), # all 3 axes                     -> IMPACT
          "tumble-flip":  ((0, 800, 0), 300, (0, 0, 0), 0)}     # goes UPSIDE DOWN (~177 deg)    -> IMPACT
# w1 (11 Dec 2026): DRONE HITS DRONE ("dronehit"). Two SITL drones: your Q250 (instance 0, watch_real) hovers; a
# STRIKER (instance 1, the same q250.json, 0.545 kg) flies into it. SITL has no contact between vehicles, so the pilot
# detects the touch from both drones' TRUE state (SIM_STATE, 50 Hz) and applies the bump to BOTH with
# SIM_SHOVE / SIM_TWIST, from a rigid-body impact (mass + inertia from q250.json, guards = round rims).
DH_MASS = 0.5445                         # kg, q250.json "mass" (both drones)
DH_INERTIA = (0.0025, 0.0028, 0.0046)    # kg m^2, q250.json "moment_inertia" (body x, y, z)
DH_GUARD_R = 0.20                        # m, centre -> outer edge of the prop guards (0.125 arm + 0.0635 prop + 0.01)
DH_RIM = 0.03                            # m, half the guard / frame height (a round rim, 6 cm tall)
DH_E = 0.3                               # restitution: 0 = sticks, 1 = perfect bounce (plastic guards ~0.3)
DH_FRICTION = 0.3                        # rim-on-rim friction (glancing hits spin the target)
DH_CONTACT_MS = 10                       # ms the guards are in contact (hard plastic ~10 ms; SITL 10 Dec: a 10 ms
                                         #   push keeps ~85 % of its spin, 30 ms lets ArduPilot fight it during contact)
DH_HEIGHT = 20.0                         # m, both drones hover here (your field plan for drone hits: 20 m)
DH_START_M = 12.0                        # m, the striker starts this far from your Q250
DH_PASSES = [  # name, closing speed m/s, comes FROM (deg, 0 = north), side offset m, height offset m (+ = striker higher)
    ("side-2",       2.0, 270, 0.00,  0.000),   # straight into the side, same height: mostly a push
    ("edge-high-3",  3.0, 180, 0.00,  0.040),   # 4 cm higher: its guard rides onto your guard edge -> roll
    ("glance-3",     3.0,  90, 0.22,  0.015),   # off-centre: a glancing touch -> spin + push
    ("edge-low-5",   5.0,   0, 0.00, -0.040),   # 4 cm lower, faster: hits your guard edge from below -> roll
    ("hard-8",       8.0, 270, 0.08,  0.040)]   # fast FPV pass, high edge, a little off-centre: the biggest hit
DH_BELOW_PASSES = [  # w1 (11 Dec) "dronehitbelow": the striker climbs INTO your Q250 from below.
    # name, climb speed m/s, offset direction (deg, 0 = north), how far off-centre (m)
    ("below-centre-2", 2.0,   0, 0.00),   # straight up under the middle: pushes it up
    ("below-arm-3",    3.0,  90, 0.15),   # under one arm: lifts one side -> roll / pitch
    ("below-edge-3",   3.0,   0, 0.30),   # under the guard edge: the longest lever -> the biggest tilt
    ("below-arm-5",    5.0, 270, 0.15),   # faster under an arm
    ("below-edge-5",   5.0, 180, 0.30),   # faster under the edge
    ("below-arm-7",    7.0,   0, 0.15),   # harder (12 Dec): under an arm at 7 m/s
    ("below-edge-7",   7.0,  90, 0.30),   # harder: under the edge at 7 m/s
    ("below-arm-8",    8.0, 180, 0.15),   # hardest: under an arm at 8 m/s
    ("below-edge-8",   8.0, 270, 0.30)]   # hardest: under the edge at 8 m/s
REAL_CONTACT = False                     # 12 Dec: --real-contact = MuJoCo (mujoco_q250.py) does the real touch;
                                         # sim_pilot then only predicts / logs the bump, it does NOT add it
CONTACT_MARGIN = 0.0                     # m; --real-contact sets 0.03: MuJoCo stops the guards AT touching (no
                                         # overlap), so "touch" = the guard rings within 3 cm of each other
NO_PREDICTION = {"vn": float("nan"), "J": float("nan"), "n_up": float("nan"),
                 "target": {"dv": [float("nan")] * 3, "dw": [float("nan")] * 3}}   # real contact: MuJoCo has the numbers
BALL_THROWS = [  # 12 Dec "ballhit" (MuJoCo only): a ball thrown at your hovering Q250 - it is NOT told
    # name, speed m/s, comes FROM (deg, 0 = north), path (deg, - = from below), mass kg, aim off-centre m
    ("tennis-side-10",   10.0,  90,   0, 0.06, 0.15),   # tennis ball from the side, hits an arm
    ("tennis-side-20",   20.0, 270,   0, 0.06, 0.15),   # a hard throw
    ("tennis-below-15",  15.0,   0, -45, 0.06, 0.15),   # from below, 45 deg up
    ("cricket-side-15",  15.0, 180,   0, 0.16, 0.15),   # heavy ball (cricket / baseball size)
    ("cricket-below-20", 20.0,  90, -45, 0.16, 0.15)]   # heavy ball, hard, from below
BALL_CMD = ("127.0.0.1", 9100)           # mujoco_q250.py listens for throw commands here (TCP)
DH_BELOW_START = 10.0                    # m below your Q250 where the striker starts its climb (room to reach 8 m/s)
DH_STRIKER_CLIMB = {"WPNAV_SPEED_UP": 1000, "WPNAV_ACCEL_Z": 500, "WPNAV_SPEED_DN": 300}   # STRIKER ONLY (GUIDED
                                         # climb cap 2.5 -> 10 m/s, 1 -> 5 m/s/s, descent 1.5 -> 3 m/s; ArduPilot
                                         # ranges 10-1000 / 50-500 / 10-500). Your Q250 is untouched.
DH_BELOW_MOVE = 5.0                      # w2 (12 Dec): m/s sideways while the striker waits 10 m below your Q250
DH_BELOW_VZ = 3.0                        # w2: m/s up / down while getting to the 10 m-below level
DH_BELOW_TOL = 0.10                      # w2: m, how close under the hit spot before the climb (was 0.05; the climb
                                         #   itself keeps steering under the spot)
THROWS = {"up": ((0, 0, -30), (0, 0, 0)),          # field C: straight up
          "gentle": ((0, 0, -30), (0, 20, 0)),     # ~4-5 rad/s pitch, rising ~6 m/s, like throws 1-5
          "flip": ((0, 0, -45), (0, 65, 0))}       # ~15.6 rad/s pitch, like throw 6


class Pilot:
    def __init__(self, conn):
        self.m = mavutil.mavlink_connection(conn, source_system=255)
        self.m.wait_heartbeat()
        self.m.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, 33, 100000, 0, 0, 0, 0, 0)
        self.st = {1: 1500, 2: 1500, 4: 1500, 3: 988, 5: 1000, 7: 1000, 8: ALTHOLD, 9: 1000, 11: 1000, 12: 1000, 13: 1000, 14: 1000, 15: 1000, 16: 1000}
        self.mode, self.armed, self.alt, self.t0 = "", False, 0.0, time.time()
        self.truth, self.name = None, ""                  # w1 dronehit: true state; "STRIKER" for the second drone

    def log(self, s):
        print(f"{time.time() - self.t0:6.1f}s  {self.name}{s}", flush=True)

    def stream_truth(self, hz=50):
        """w1 dronehit: ask the simulator for SIM_STATE (true position / speed / attitude)."""
        self.m.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, 108, int(1e6 / hz), 0, 0, 0, 0, 0)

    def set_mode(self, name):
        """w1 dronehit: change mode by MAVLink (the striker has no GUIDED switch position)."""
        num = {"GUIDED": 4, "LAND": 9, "POSHOLD": 16}[name]
        self.m.mav.set_mode_send(1, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, num)

    def vel(self, vn, ve, vd):
        """w1 dronehit: GUIDED velocity command (m/s, north / east / down)."""
        self.m.mav.set_position_target_local_ned_send(0, 1, 1, mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b0000110111000111,
                                                      0, 0, 0, vn, ve, vd, 0, 0, 0, 0, 0)

    def ps(self, name, v):
        self.m.mav.param_set_send(1, 1, name.encode(), float(v), 9)

    def gp(self, name, timeout=3.0):
        """c: read one parameter back from the FC. Returns the value, or None if it does not answer."""
        self.m.mav.param_request_read_send(1, 1, name.encode(), -1)
        t = time.time() + timeout
        while time.time() < t:
            h = self.m.recv_match(type="PARAM_VALUE", blocking=False)
            if h is not None:
                pid = h.param_id.decode(errors="ignore") if isinstance(h.param_id, bytes) else h.param_id
                if pid.rstrip("\x00") == name:
                    return round(float(h.param_value), 3)
            self.pump()
            time.sleep(0.02)
        return None

    def pump(self):                                  # one radio frame out, all FC messages in
        s = self.st
        self.m.mav.rc_channels_override_send(1, 1, s[1], s[2], s[3], s[4], s[5], 1500, s[7], s[8], s[9], 1500,
                                             s[11], s[12], s[13], s[14], s[15], s[16], 0, 0)
        while True:
            h = self.m.recv_match(blocking=False)
            if h is None:
                break
            ty = h.get_type()
            if ty == "HEARTBEAT" and h.get_srcSystem() == 1 and h.type != 6:
                a, md = bool(h.base_mode & 128), mavutil.mode_string_v10(h)
                if (a, md) != (self.armed, self.mode):
                    self.log(f"   FC: {'ARMED' if a else 'disarmed'} {md}")
                self.armed, self.mode = a, md
            elif ty == "GLOBAL_POSITION_INT":
                self.alt = h.relative_alt / 1000
            elif ty == "SIM_STATE":                    # w1 dronehit: the simulator's TRUE state
                lat = h.lat_int / 1e7 if getattr(h, "lat_int", 0) else (h.lat / 1e7 if abs(h.lat) > 1000 else h.lat)
                lon = h.lon_int / 1e7 if getattr(h, "lon_int", 0) else (h.lon / 1e7 if abs(h.lon) > 1000 else h.lon)
                self.truth = {"lat": lat, "lon": lon, "alt": h.alt, "v": (h.vn, h.ve, h.vd),
                              "q": (h.q1, h.q2, h.q3, h.q4), "t": time.time(),
                              "rate": math.sqrt(h.xgyro ** 2 + h.ygyro ** 2 + h.zgyro ** 2),
                              "pq": math.hypot(h.xgyro, h.ygyro), "r": abs(h.zgyro),
                              "tilt": math.degrees(math.acos(max(-1.0, min(1.0, math.cos(h.roll) * math.cos(h.pitch)))))}

    def tick(self, sec):
        t = time.time() + sec
        while time.time() < t:
            self.pump()
            if getattr(self, "partner", None) is not None:   # 12 Dec dronehit: keep the striker's radio alive too,
                self.partner.pump()                          # or its RC override times out (RC_OVERRIDE_TIME 3 s)
            time.sleep(0.05)

    def watch_ground(self, sec, force_thrust=None):
        """Safety tests: watch the height for sec seconds; CH7 (motors off) above 3 m, like you did on 14 Nov.
        force_thrust: also send a 'thrust' command from outside, 200 times a second (a take-off nobody asked for)."""
        t0, top, t_pump, t_dis, a0 = time.time(), -9.0, 0.0, None, self.alt
        while time.time() - t0 < sec:
            if force_thrust is not None and self.armed:
                self.m.mav.set_attitude_target_send(0, 1, 1, 0b00000111, [1, 0, 0, 0], 0, 0, 0, force_thrust)
            if time.time() - t_pump > 0.05:
                self.pump(); t_pump = time.time()
                top = max(top, self.alt - a0)
                if not self.armed and t_dis is None:
                    t_dis = time.time() - t0
                if self.alt - a0 > 3.0 and self.st[7] == 1000:
                    self.st[7] = 1900; self.log(f"   PILOT CH7 (motors off) at {self.alt - a0:.1f} m above the start")
            time.sleep(0.005)
        return top, t_dis

    def arm(self):                                   # CH9 switch (RC9_OPTION 154): disarm position first, then arm
        self.st[9] = 1000; self.tick(0.6); self.st[9] = 1900; self.tick(2)
        self.log(f"PILOT CH9 arm -> {'ARMED' if self.armed else 'NOT ARMED'} {self.mode}")
        return self.armed

    def ch5_on(self):
        self.st[5] = 1900; t = time.time()
        while time.time() - t < 3 and self.mode != "GUIDED_NOGPS":
            self.tick(0.1)
        self.tick(0.4); self.log(f"PILOT CH5 ON -> {self.mode} (READY = GUIDED_NOGPS)")

    def throw(self, kind):
        (sx, sy, sz), (tx, ty, tz) = THROWS[kind]
        for n, v in (("SIM_SHOVE_X", sx), ("SIM_SHOVE_Y", sy), ("SIM_SHOVE_Z", sz),
                     ("SIM_TWIST_X", tx), ("SIM_TWIST_Y", ty), ("SIM_TWIST_Z", tz)):
            self.ps(n, v)
        time.sleep(0.2)
        self.ps("SIM_SHOVE_TIME", 300)
        if any((tx, ty, tz)):
            self.ps("SIM_TWIST_TIME", 300)
        self.log(f"THROWER: {kind} throw")

    def knock(self, kind, wait=60):
        """w1: knock the hovering drone from outside (no button). Waits for GUIDED -> back to POSHOLD (the watch
        took over and handed back), or 4 s with no GUIDED (the watch did NOT take over)."""
        (tx, ty, tz), tms, (sx, sy, sz), sms = KNOCKS[kind]
        for n, v in (("SIM_SHOVE_X", sx), ("SIM_SHOVE_Y", sy), ("SIM_SHOVE_Z", sz),
                     ("SIM_TWIST_X", tx), ("SIM_TWIST_Y", ty), ("SIM_TWIST_Z", tz)):
            self.ps(n, v)
        self.tick(0.3)
        h0, low, guided, t = self.alt, self.alt, False, time.time()
        if any((sx, sy, sz)):
            self.ps("SIM_SHOVE_TIME", sms)
        if any((tx, ty, tz)):
            self.ps("SIM_TWIST_TIME", tms)
        self.log(f"KNOCK: {kind} at {h0:.1f} m (nobody presses a button)")
        while time.time() - t < wait:
            self.tick(0.1); low = min(low, self.alt)
            guided = guided or self.mode == "GUIDED"
            if (guided and self.mode == "POSHOLD") or (not guided and time.time() - t > 4.0):
                break
        self.log(f"   after {kind}: {'the watch TOOK OVER and handed back' if guided else 'NO take-over'} - mode "
                 f"{self.mode}, height {self.alt:.1f} m, lowest {low:.1f} m (lost {h0 - low:.1f} m)")
        return guided

    def sticks(self, sec):
        """w1: normal flying for the watch test - full roll, pitch and yaw stick, like your 6 Dec flying."""
        self.log(f"PILOT normal flying {sec:.0f} s: full roll / pitch / yaw stick, one at a time")
        t, i = time.time(), 0
        moves = [(1, 1900), (1, 1100), (2, 1100), (2, 1900), (4, 1900), (4, 1100), (1, 1900), (2, 1100)]
        while time.time() - t < sec:
            ch, v = moves[i % len(moves)]
            self.st[ch] = v; self.tick(1.5); self.st[ch] = 1500; self.tick(1.0); i += 1
        self.st[1] = self.st[2] = self.st[4] = 1500; self.tick(3)
        self.log(f"   after normal flying: mode {self.mode}, height {self.alt:.1f} m")

    def watch_landing(self, max_s=60):
        t, tg = time.time(), None
        while self.armed and time.time() - t < max_s:
            self.tick(0.2)
            if self.mode == "GUIDED" and tg is None:
                tg = time.time()
            if self.mode == "LAND" and tg is not None and tg > 0:
                self.log(f"   GUIDED hold lasted {time.time() - tg:.1f} s, height {self.alt:.2f} m"); tg = -1
        self.tick(5); self.log(f"after landing: {'ARMED' if self.armed else 'disarmed'} {self.mode}")
        self.st[5] = 1000; self.tick(1)

    def climb_to(self, alt):
        self.st[8] = POSHOLD; self.st[3] = 1800 if self.alt < alt else 1250; t = time.time()
        while abs(self.alt - alt) > 0.8 and time.time() - t < 60:
            self.tick(0.2)
            if (self.st[3] > 1500 and self.alt > alt) or (self.st[3] < 1500 and self.alt < alt):
                break
        self.st[3] = 1500; self.tick(3); self.log(f"PILOT hovering POSHOLD at {self.alt:.1f} m")

    def level(self, name):
        """d: press one RIGHT button (CH14 easy / CH15 medium / CH16 hard) like a thumb press, then let go."""
        ch = {"easy": 14, "medium": 15, "hard": 16}[name]
        self.st[ch] = 1900; self.log(f"PILOT right button CH{ch} -> level {name}"); self.tick(0.6)
        self.st[ch] = 1000; self.tick(1.0)

    def hit(self, ch, wait=60):                      # e: room for the fly-back (up to 30 s)
        self.st[ch] = 1900; self.log(f"PILOT CH{ch} ON"); t, guided, low = time.time(), False, self.alt
        while time.time() - t < wait:
            self.tick(0.1); low = min(low, self.alt)
            guided = guided or self.mode == "GUIDED"
            if guided and self.mode == "POSHOLD":
                break
        self.log(f"   after CH{ch}: mode {self.mode}, height {self.alt:.1f} m, lowest {low:.1f} m")
        self.st[ch] = 1000; self.tick(2)


def _rot(q):
    """Body -> world (NED) rotation matrix from a quaternion (w, x, y, z)."""
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def _mv(M, v):
    return [sum(M[i][k] * v[k] for k in range(3)) for i in range(3)]


def _mtv(M, v):
    return [sum(M[k][i] * v[k] for k in range(3)) for i in range(3)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _inv_inertia_world(R, v):
    """I^-1 v with I in the world frame: R diag(1/I) R^T v."""
    b = _mtv(R, v)
    return _mv(R, [b[i] / DH_INERTIA[i] for i in range(3)])


def rel_ned(a, b):
    """Where drone b is, seen from drone a (m, north / east / down), from their true lat / lon / alt."""
    n = (b["lat"] - a["lat"]) * 111319.5
    e = (b["lon"] - a["lon"]) * 111319.5 * math.cos(math.radians(a["lat"]))
    return [n, e, -(b["alt"] - a["alt"])]


def contact(tgt, stk, d=None):
    """w1 dronehit: are the two guard rims touching? Each guard = a round rim (radius DH_GUARD_R, half-height DH_RIM).
    d = the striker's position seen from the target (NED); None = from the true states.
    Returns None, or (normal target->striker (NED), contact point from the target centre, gap_h, dz, d)."""
    d = rel_ned(tgt, stk) if d is None else d
    dh = math.hypot(d[0], d[1])
    dz = -d[2]                                       # + = striker higher
    nh = [d[0] / dh, d[1] / dh, 0.0] if dh > 1e-6 else [1.0, 0.0, 0.0]
    core = DH_GUARD_R - DH_RIM                       # centre of the rim tube
    gap_h = dh - 2 * core
    if gap_h < 0:                                    # w1: one drone ABOVE the other (they overlap seen from above):
        if abs(dz) > 2 * DH_RIM + CONTACT_MARGIN:    #   face on face - the striker's top meets your Q250's underside
            return None
        sgn = 1.0 if dz < 0 else -1.0               # NED: striker below -> the normal points down (+z)
        n = [0.0, 0.0, sgn]
        r_t = [dh / 2 * nh[0], dh / 2 * nh[1], sgn * DH_RIM]   # middle of the overlap, on the touching face
        return n, r_t, gap_h, dz, d
    dist = math.hypot(gap_h, dz)
    if dist > 2 * DH_RIM + CONTACT_MARGIN:
        return None
    n = [(gap_h * nh[0]) / dist, (gap_h * nh[1]) / dist, -dz / dist]      # NED: up = -z
    r_t = [core * nh[i] + DH_RIM * n[i] for i in range(3)]
    return n, r_t, gap_h, dz, d


def first_touch(tgt, stk, d_prev, d_now):
    """The striker moves 6-10 cm between two 50 Hz readings: find the FIRST touching point between the last
    non-touching and the first touching position (the real hit angle), by halving the step 14 times."""
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = (lo + hi) / 2
        d = [d_prev[i] + mid * (d_now[i] - d_prev[i]) for i in range(3)]
        if contact(tgt, stk, d) is None:
            lo = mid
        else:
            hi = mid
    d = [d_prev[i] + hi * (d_now[i] - d_prev[i]) for i in range(3)]
    return contact(tgt, stk, d)


def impact(tgt, stk, hit):
    """Rigid-body impulse between two equal drones (mass, inertia, restitution, friction). Returns, for each drone,
    the body-frame push (m/s^2) and spin push (rad/s^2) to apply for DH_CONTACT_MS, plus numbers for the log."""
    n, r_t, gap_h, dz, d = hit
    r_s = [r_t[i] - d[i] for i in range(3)]          # contact point seen from the striker centre
    Rt, Rs = _rot(tgt["q"]), _rot(stk["q"])
    v_rel = [stk["v"][i] - tgt["v"][i] for i in range(3)]       # striker relative to target (centre speeds)
    vn = -_dot(v_rel, n)                             # closing speed along the normal (> 0 = coming together)
    if vn <= 0:
        return None
    def k(Rm, r, u):                                 # rotational part of the effective mass
        rxu = _cross(r, u)
        return _dot(_cross(_inv_inertia_world(Rm, rxu), r), u)
    inv_m = 2 / DH_MASS + k(Rt, r_t, n) + k(Rs, r_s, n)
    Jn = (1 + DH_E) * vn / inv_m
    vt = [v_rel[i] + vn * n[i] for i in range(3)]    # sliding part of the relative speed
    vts = math.sqrt(_dot(vt, vt))
    Jt = 0.0 if vts < 1e-6 else min(DH_FRICTION * Jn, vts / (2 / DH_MASS))
    tdir = [0.0, 0.0, 0.0] if vts < 1e-6 else [vt[i] / vts for i in range(3)]
    P_t = [-Jn * n[i] + Jt * tdir[i] for i in range(3)]          # impulse ON the target (N s, world)
    out = {}
    for name, R, r, P in (("target", Rt, r_t, P_t), ("striker", Rs, r_s, [-x for x in P_t])):
        dv_b = _mtv(R, [x / DH_MASS for x in P])
        dw_b = _mtv(R, _inv_inertia_world(R, _cross(r, P)))
        s = 1000.0 / DH_CONTACT_MS
        out[name] = {"shove": [x * s for x in dv_b], "twist": [x * s for x in dw_b], "dv": dv_b, "dw": dw_b}
    out["J"], out["vn"], out["n_up"] = math.sqrt(Jn ** 2 + Jt ** 2), vn, -n[2]
    return out


def apply_bump(p, b):
    """Send the bump to one simulator: the 6 values first, then the 2 times (the time starts it)."""
    for nm, v in zip(("SIM_SHOVE_X", "SIM_SHOVE_Y", "SIM_SHOVE_Z", "SIM_TWIST_X", "SIM_TWIST_Y", "SIM_TWIST_Z"),
                     b["shove"] + b["twist"]):
        p.ps(nm, round(v, 2))
    p.ps("SIM_TWIST_TIME", DH_CONTACT_MS)
    p.ps("SIM_SHOVE_TIME", DH_CONTACT_MS)


def ballhit(p):
    """12 Dec (MuJoCo only): your Q250 (p, watch_real) hovers at DH_HEIGHT; mujoco_q250.py throws BALL_THROWS at it."""
    import socket
    OUTD = Path("runs") / "sim_pilot"
    OUTD.mkdir(parents=True, exist_ok=True)
    fn = OUTD / f"ballhit_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    rows = []
    p.stream_truth()
    p.log(f"== ballhit: your Q250 hovers at {DH_HEIGHT:.0f} m (PosHold, sticks middle, NO button); MuJoCo throws "
          f"{len(BALL_THROWS)} balls at it - it is NOT told")
    p.arm(); p.climb_to(DH_HEIGHT)
    for name, speed, frm, elev, mass, off in BALL_THROWS:
        p.climb_to(DH_HEIGHT); p.tick(3)
        h0, low, guided, t1 = p.alt, p.alt, False, time.time()
        with socket.create_connection(BALL_CMD, timeout=3) as sock:            # TCP: Windows -> WSL works
            sock.sendall((json.dumps({"cmd": "throw", "speed": speed, "from": frm, "elev": elev, "mass": mass,
                                      "dist": 3.0, "off": off}) + "\n").encode())
        p.log(f"BALL {name}: {mass * 1000:.0f} g at {speed:.0f} m/s from {frm} deg, path {elev:+d} deg, aimed "
              f"{off * 100:.0f} cm off-centre - your Q250 is NOT told")
        pk = {"rate": 0.0, "pq": 0.0, "r": 0.0, "tilt": 0.0}
        while time.time() - t1 < 1.5:                    # the ball needs ~0.2-0.3 s to arrive
            p.tick(0.02)
            if p.truth is not None:
                for kk in pk:
                    pk[kk] = max(pk[kk], p.truth[kk])
        while time.time() - t1 < 60:
            p.tick(0.05)
            low = min(low, p.alt)
            guided = guided or p.mode == "GUIDED"
            if (guided and p.mode == "POSHOLD") or (not guided and time.time() - t1 > 5.0):
                break
        p.log(f"   your Q250 really did (first 1.5 s): peak spin {pk['rate']:.1f} rad/s (roll/pitch {pk['pq']:.1f}, yaw "
              f"{pk['r']:.1f}), peak tilt {pk['tilt']:.0f} deg")
        p.log(f"   after {name}: {'the watch TOOK OVER and handed back' if guided else 'NO take-over'} - mode {p.mode}, "
              f"height {p.alt:.1f} m, lowest {low:.1f} m (lost {h0 - low:.1f} m)")
        rows.append({"ball": name, "speed_ms": speed, "from_deg": frm, "path_deg": elev, "mass_kg": mass,
                     "aim_off_m": off, "peak_rate_rads": round(pk["rate"], 1), "peak_tilt_deg": round(pk["tilt"], 1),
                     "watch_took_over": guided, "height_before_m": round(h0, 2), "lowest_m": round(low, 2),
                     "lost_m": round(h0 - low, 2)})
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    p.log(f"saved {fn}")
    p.log("landing: PosHold, stick low"); p.st[3] = 1300; t = time.time()
    while p.alt > 0.3 and time.time() - t < 90:
        p.tick(0.1)
    p.st[3] = 988; p.tick(2); p.st[9] = 1000; p.tick(2)


def dronehit(p, s, below=False):
    """w1 (11 Dec 2026): your Q250 (p, watch_real) hovers at DH_HEIGHT; the striker (s) flies into it DH_PASSES
    (from the side), or climbs into it from below DH_BELOW_PASSES (below=True)."""
    OUTD = Path("runs") / "sim_pilot"
    OUTD.mkdir(parents=True, exist_ok=True)
    fn = OUTD / f"dronehit{'below' if below else ''}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    rows = []
    for d in (p, s):
        d.stream_truth()
    s.name = "STRIKER "
    for k, v in YOUR_VALUES.items():
        s.ps(k, v)
    if below:                                            # read by ArduPilot when it enters GUIDED, so set them first
        for k, v in DH_STRIKER_CLIMB.items():
            s.ps(k, v)
    s.tick(2)
    if below:
        s.log("climb limits: " + ", ".join(f"{k} = {s.gp(k)}" for k in DH_STRIKER_CLIMB))
    passes = ([(nm, sp, fr, off, None) for nm, sp, fr, off in DH_BELOW_PASSES] if below
              else [(nm, sp, fr, sd, dz) for nm, sp, fr, sd, dz in DH_PASSES])
    p.log(f"== dronehit{'below' if below else ''}: your Q250 hovers at {DH_HEIGHT:.0f} m (PosHold, sticks middle, NO button); "
          f"a second drone (same 0.545 kg Q250) {'climbs into it from below' if below else 'flies into it'} {len(passes)} times")
    p.arm(); p.climb_to(DH_HEIGHT)
    if not s.arm():
        s.tick(5); s.arm()
    wait_alt = DH_HEIGHT - DH_BELOW_START if below else DH_HEIGHT + 3   # w2: below passes wait 10 m BELOW your Q250
    s.st[8] = POSHOLD; s.st[3] = 1800; t = time.time()
    while s.alt < wait_alt - 0.5 and time.time() - t < 60:
        s.tick(0.1); p.pump()
    s.st[3] = 1500; s.tick(1); s.set_mode("GUIDED"); s.tick(1)
    p.partner = s                                        # 12 Dec: while your Q250 waits / climbs, the striker keeps its radio
    s.log(f"in GUIDED at {s.alt:.1f} m - " + (f"it waits {DH_BELOW_START:.0f} m below your Q250 between passes" if below
                                              else "it flies 3 m above your Q250 between passes"))

    def both(sec=0.02):
        p.pump(); s.pump(); time.sleep(sec)

    def go_to(target_ne, dz_up, max_v=3.0, tol=0.4, timeout=40, max_vz=1.5, ztol=0.05):
        t0 = time.time()
        while time.time() - t0 < timeout:
            both()
            if p.truth is None or s.truth is None:
                continue
            r = rel_ned(p.truth, s.truth)                # striker seen from the target
            en, ee = target_ne[0] - r[0], target_ne[1] - r[1]
            ez = (-r[2]) - dz_up
            dist = math.hypot(en, ee)
            sp = min(max_v, 0.8 * dist)
            vn, ve = (en / dist * sp, ee / dist * sp) if dist > 1e-3 else (0.0, 0.0)
            s.vel(vn, ve, max(-max_vz, min(max_vz, 1.2 * ez)))
            if dist < tol and abs(ez) < ztol and math.hypot(*s.truth["v"][:2]) < 0.3:
                return True
        return False

    def down_below(away):
        """w2 (12 Dec): get the striker to the waiting level (DH_BELOW_START m under your Q250) without passing near it:
        if its centre is above your Q250's AND it is within 3 m sideways, it first steps 4 m out ('away', at least 1 m
        above it), then goes down. Already under it: straight down (that is away from it)."""
        if p.truth is None or s.truth is None:
            return
        r = rel_ned(p.truth, s.truth)
        if -r[2] < -DH_BELOW_START + 1.0:                # already down there
            return
        if -r[2] > 0.0 and math.hypot(r[0], r[1]) < 3.0:    # above your Q250's centre and close: out first, >= 1 m up
            go_to([away[0] * 4.0, away[1] * 4.0], max(-r[2], 1.0), max_v=DH_BELOW_MOVE, tol=0.5, ztol=0.5)
            r = rel_ned(p.truth, s.truth)
        go_to([r[0], r[1]], -DH_BELOW_START, max_v=DH_BELOW_MOVE, tol=0.5, max_vz=DH_BELOW_VZ, ztol=0.3)

    for name, speed, frm, side, dz in passes:
        if s.mode != "GUIDED":                           # 12 Dec: never start a pass with the striker in the wrong mode
            s.log(f"was in {s.mode} - back to GUIDED"); s.set_mode("GUIDED"); s.tick(1)
        a = math.radians(frm)
        u = [math.cos(a), math.sin(a)]                   # from the target towards where the striker starts
        perp = [-u[1], u[0]]
        if below:                                        # w1: under the hit spot, DH_BELOW_START m lower
            spot = [u[0] * side, u[1] * side]
            s.log(f"to the start point of {name}: {DH_BELOW_START:.0f} m below, {side * 100:.0f} cm off-centre ({frm} deg)")
            down_below(u)                                # w2: stays 10 m below - no climbing back above, no 12 m detour
            go_to(spot, -DH_BELOW_START, max_v=DH_BELOW_MOVE, tol=DH_BELOW_TOL, max_vz=DH_BELOW_VZ)
        else:
            start = [u[0] * DH_START_M + perp[0] * side, u[1] * DH_START_M + perp[1] * side]
            s.log(f"to the start point of {name}: {DH_START_M:.0f} m away, from {frm} deg")
            go_to(start, 3.0)                            # travel 3 m above, then come down to the pass height
            go_to(start, dz, max_v=1.0, tol=0.15)
        for _ in range(100):
            both(); s.vel(0, 0, 0)
        if below:
            p.log(f"PASS {name}: the striker climbs into your Q250 at {speed:.0f} m/s, {side * 100:.0f} cm off-centre "
                  f"- your Q250 is NOT told")
        else:
            p.log(f"PASS {name}: the striker flies in at {speed:.0f} m/s (side {side:+.2f} m, height {dz * 100:+.1f} cm) "
                  f"- your Q250 is NOT told")
        h0, low, guided, hit, t0 = p.alt, p.alt, False, None, time.time()
        r_prev = None
        while time.time() - t0 < 12:
            both(0.005)
            if p.truth is None or s.truth is None:
                continue
            r = rel_ned(p.truth, s.truth)
            if below:                                    # hold under the spot, climb at the pass speed
                hn, he = spot[0] - r[0], spot[1] - r[1]
                s.vel(max(-1.0, min(1.0, 2.0 * hn)), max(-1.0, min(1.0, 2.0 * he)), -speed)
            else:
                aim = [perp[0] * side - r[0], perp[1] * side - r[1]]
                da = math.hypot(*aim)
                s.vel(aim[0] / da * speed, aim[1] / da * speed, max(-1.0, min(1.0, 3.0 * ((-r[2]) - dz))))
            c = contact(p.truth, s.truth, r)
            if c is not None and r_prev is not None:
                c = first_touch(p.truth, s.truth, r_prev, r)
            if c is not None and REAL_CONTACT:               # real contact: MuJoCo did the touch, nothing to add
                hit = NO_PREDICTION
                break
            if c is not None:
                b = impact(p.truth, s.truth, c)
                if b is not None:
                    if not REAL_CONTACT:
                        apply_bump(p, b["target"]); apply_bump(s, b["striker"])
                    hit = b
                    break
            if (below and -r[2] > 1.0) or (not below and _dot(r[:2], u) < -1.0):   # passed it without touching
                break
            if c is None:
                r_prev = r
        if hit is None:
            p.log(f"   {name}: MISSED (no touch) - next pass")
            rows.append({"pass": name, "speed_cmd": speed, "touch": False})
            if below:
                down_below(u)                            # w2: step out 4 m, back down to 10 m below
            else:
                go_to([u[0] * DH_START_M, u[1] * DH_START_M], 3.0)
            continue
        t = hit["target"]
        if REAL_CONTACT:
            p.log("   TOUCH: the drones touched in MuJoCo (real contact - impulse / force: see the mujoco_q250 window)")
        else:
            p.log(f"   TOUCH: closing {hit['vn']:.2f} m/s, impulse {hit['J']:.3f} N s, normal {hit['n_up']:+.2f} up | "
                  f"your Q250 gets push {math.sqrt(_dot(t['dv'], t['dv'])):.2f} m/s, spin "
                  f"{math.sqrt(_dot(t['dw'], t['dw'])):.1f} rad/s (body {t['dw'][0]:+.1f} {t['dw'][1]:+.1f} {t['dw'][2]:+.1f})")
        t1 = time.time()
        pk = {"rate": 0.0, "pq": 0.0, "r": 0.0, "tilt": 0.0}
        extra, t_bump, r_prev = 0, t1, None
        def clear_of():                                  # 12 Dec, real contact: is the striker 1.5 m away yet?
            rr = rel_ned(p.truth, s.truth)              # w2: below = 1.5 m under it, OR 3 m to the side (after a
            return ((rr[2] > 1.5 or math.hypot(rr[0], rr[1]) > 3.0) if below   # fast hit it can fly up PAST it)
                    else (math.hypot(rr[0], rr[1]) > 1.5))

        def safe_step():                                 # w2 (12 Dec): below passes - away from your Q250, then down
            rr = rel_ned(p.truth, s.truth)
            up, hd = -rr[2], math.hypot(rr[0], rr[1])
            if up > 0.0 and hd < 3.0:                    # its centre ABOVE yours (a fast hit carries the striker 4-7 m
                dn, de = (rr[0] / hd, rr[1] / hd) if hd > 0.3 else (u[0], u[1])   # up past it): sideways OUT first,
                s.vel(dn * 3.0, de * 3.0, -1.0 if (up > 0 and hd < 1.5) else 0.0)  # never down onto it
            else:                                        # under it (even just touching), or 3 m+ to the side: down
                s.vel(0.0, 0.0, max(0.0, min(DH_BELOW_VZ, 1.2 * (up + DH_BELOW_START))))
        while (time.time() - t1 < 1.0 or                 # the striker backs off (as a real pilot would);
               (REAL_CONTACT and not clear_of() and time.time() - t1 < 4.0)):   # real contact: until 1.5 m clear
            both(0.005)
            if below and REAL_CONTACT and time.time() - t1 >= 1.0:
                safe_step()                              # w2: after the first 1 s (unchanged), away then down
            else:
                s.vel(0.0, 0.0, 2.0) if below else s.vel(u[0] * 2.0, u[1] * 2.0, -0.5)
            if time.time() - t1 < 1.0:
                for kk in pk:
                    pk[kk] = max(pk[kk], p.truth[kk])
            # 12 Dec: a 2nd (3rd...) touch while it is still moving - e.g. it keeps climbing after a fast off-centre hit
            r = rel_ned(p.truth, s.truth)
            c = contact(p.truth, s.truth, r) if (time.time() - t_bump > 0.03 and not REAL_CONTACT) else None
            if c is not None and r_prev is not None:
                c = first_touch(p.truth, s.truth, r_prev, r)
            if c is not None:
                b = impact(p.truth, s.truth, c)
                if b is not None:
                    if not REAL_CONTACT:
                        apply_bump(p, b["target"]); apply_bump(s, b["striker"])
                    extra, t_bump = extra + 1, time.time()
                    p.log(f"   TOUCH again (+{(t_bump - t1) * 1000:.0f} ms): closing {b['vn']:.2f} m/s, impulse "
                          f"{b['J']:.3f} N s, spin kick {math.sqrt(_dot(b['target']['dw'], b['target']['dw'])):.1f} rad/s")
            if c is None:
                r_prev = r
        while time.time() - t1 < 60:
            safe_step() if below else s.vel(0.0, 0.0, 0.0)
            both(0.05)
            low = min(low, p.alt)
            guided = guided or p.mode == "GUIDED"
            if (guided and p.mode == "POSHOLD") or (not guided and time.time() - t1 > 5.0):
                break
        p.log(f"   your Q250 really did (first 1 s): peak spin {pk['rate']:.1f} rad/s (roll/pitch {pk['pq']:.1f}, yaw "
              f"{pk['r']:.1f}), peak tilt {pk['tilt']:.0f} deg")
        p.log(f"   after {name}: {'the watch TOOK OVER and handed back' if guided else 'NO take-over'} - mode {p.mode}, "
              f"height {p.alt:.1f} m, lowest {low:.1f} m (lost {h0 - low:.1f} m)")
        rows.append({"pass": name, "speed_cmd": speed, "touch": True, "closing_ms": round(hit["vn"], 2),
                     "impulse_Ns": round(hit["J"], 3), "normal_up": round(hit["n_up"], 2), "extra_touches": extra,
                     "target_push_ms": round(math.sqrt(_dot(t["dv"], t["dv"])), 2),
                     "target_spin_x": round(t["dw"][0], 1), "target_spin_y": round(t["dw"][1], 1),
                     "target_spin_z": round(t["dw"][2], 1), "peak_rate_rads": round(pk["rate"], 1),
                     "peak_tilt_deg": round(pk["tilt"], 1), "watch_took_over": guided,
                     "height_before_m": round(h0, 2), "lowest_m": round(low, 2), "lost_m": round(h0 - low, 2)})
        if below:                                        # w2: finish getting to 10 m below (max 8 s), no detour
            t2 = time.time()
            while time.time() - t2 < 8.0 and -rel_ned(p.truth, s.truth)[2] > -DH_BELOW_START + 0.3:
                safe_step(); both(0.05)
            down_below(u)
        else:
            for _ in range(int(6 / 0.05)):
                s.vel(0, 0, 0); both(0.05)
        p.climb_to(DH_HEIGHT)
    p.partner = None
    with open(fn, "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    p.log(f"saved {fn}")
    if below:                                            # w2: never land under your Q250 - 12 m west first
        s.log("out from under your Q250 (12 m west) before landing")
        go_to([0.0, -DH_START_M], -DH_BELOW_START, max_v=DH_BELOW_MOVE, tol=0.5, max_vz=DH_BELOW_VZ, ztol=0.5)
    s.log("lands (PosHold, stick low)"); s.set_mode("POSHOLD"); s.st[3] = 1300
    p.log("landing: PosHold, stick low"); p.st[3] = 1300; t = time.time()
    while (p.alt > 0.3 or s.alt > 0.3) and time.time() - t < 90:
        p.tick(0.1); s.tick(0.1)
    p.st[3] = s.st[3] = 988; p.tick(2); s.tick(2); p.st[9] = s.st[9] = 1000; p.tick(2); s.tick(2)
    for d in (p, s):
        for n in ("SIM_SHOVE_X", "SIM_SHOVE_Y", "SIM_SHOVE_Z", "SIM_TWIST_X", "SIM_TWIST_Y", "SIM_TWIST_Z"):
            d.ps(n, 0)
    p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode} | striker {'ARMED' if s.armed else 'disarmed'} {s.mode}")


def main(args):
    global REAL_CONTACT, CONTACT_MARGIN
    REAL_CONTACT = args.real_contact
    CONTACT_MARGIN = 0.03 if REAL_CONTACT else 0.0
    p = Pilot(args.conn)
    print("Setting YOUR drone's values in the SIMULATOR: " + ", ".join(f"{k} {v}" for k, v in YOUR_VALUES.items()))
    for k, v in YOUR_VALUES.items():
        p.ps(k, v)
    p.tick(3)
    p.log(f"start: CH8 AltHold position -> {p.mode}")
    if args.what == "field":
        p.log("== A: arm, CH5 ON, cancel with CH5 OFF")
        p.arm(); p.ch5_on(); p.st[5] = 1000; p.tick(5)
        p.log(f"A after cancel: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
        p.log("== B: arm again WITHOUT touching CH8, CH5 ON, no throw for 25 s, CH5 OFF")
        if p.arm():
            p.ch5_on(); p.tick(25); p.st[5] = 1000; p.tick(5)
            p.log(f"B after CH5 OFF: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
        p.log("== C: arm, CH5 ON, throw up, hands off (catch -> hold 10 s -> LAND)")
        if p.arm():
            p.ch5_on(); p.throw("up"); p.watch_landing()
        p.log("== D: arm, CH5 ON, throw, TAKE OVER 0.6 s later: stick MIDDLE, CH8 PosHold")
        if p.arm():
            p.ch5_on(); p.throw("up"); p.tick(0.6)
            p.st[3] = 1500; p.tick(0.15); p.st[8] = POSHOLD; p.tick(1.0)
            hs = []
            for _ in range(12):
                p.tick(0.5); hs.append(p.alt)
            p.log(f"D 6 s in PosHold, stick middle, hands off: height {min(hs):.2f}-{max(hs):.2f} m, mode {p.mode}")
            p.st[3] = 1250; t = time.time()
            while p.alt > 0.15 and time.time() - t < 30:
                p.tick(0.3)
            p.st[3] = 988; t = time.time()
            while p.armed and time.time() - t < 20:
                p.tick(0.3)
            p.st[9] = 1000; p.tick(3)
            p.log(f"D after you landed it: {'ARMED' if p.armed else 'disarmed'} {p.mode} (script must NOT change your mode)")
            p.st[5] = 1000; p.st[8] = ALTHOLD; p.tick(2)
    elif args.what in ("gentle", "flip"):
        p.log(f"== {args.what}: arm, CH5 ON, throw, hands off")
        if p.arm():
            p.ch5_on(); p.throw(args.what); p.watch_landing()
            p.st[9] = 1000; p.tick(2)
    elif args.what == "safety":
        def reset():
            p.st[5] = 1000; p.tick(4); p.st[7] = 1900; p.tick(1); p.st[7] = 1000; p.st[9] = 1000; p.tick(3)
        p.log("== S1 (= 14 Nov): thrust switch LEFT ON (GUID_OPTIONS 8), arm, CH5 ON, NO throw, watch 8 s")
        p.ps("GUID_OPTIONS", 8); p.tick(1)
        if p.arm():
            p.ch5_on(); top, td = p.watch_ground(8)
            p.log(f"S1 result: highest {top:+.2f} m above the start, mode {p.mode}, {'ARMED' if p.armed else 'disarmed'}")
        reset()
        p.log("== S2: READY first, THEN the thrust switch goes ON (after check 10), NO throw, watch 6 s")
        if p.arm():
            p.ch5_on(); p.tick(2); p.ps("GUID_OPTIONS", 8); top, td = p.watch_ground(6)
            p.log(f"S2 result: highest {top:+.2f} m above the start, mode {p.mode}, {'ARMED' if p.armed else 'disarmed'}")
        reset()
        p.log("== S3: READY, then a take-off FORCED from outside (thrust 60 %, 200 x a second), watch 5 s")
        if p.arm():
            p.ch5_on(); p.tick(1); p.ps("GUID_OPTIONS", 8); top, td = p.watch_ground(5, force_thrust=0.6)
            p.log(f"S3 result: highest {top:+.2f} m above the start, disarmed after "
                  f"{'%.2f s' % td if td is not None else 'NEVER'}, mode {p.mode}")
        reset()
        p.ps("GUID_OPTIONS", 0); p.tick(1)
        p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
    elif args.what == "hitsafety":
        # c (16 Nov): the same three things that version c adds to hit_real.py, made to happen on purpose.
        p.log("== hitsafety: hover 10 m, then break the thrust switch on purpose before each hit (guard B)")
        p.arm(); p.climb_to(10)
        p.log("== H1: GUID_OPTIONS left at 8 (the 14 Nov value) BEFORE CH13 ON")
        p.ps("GUID_OPTIONS", 8); p.tick(1); p.hit(13)
        p.log("   H1 expect in the script window: '[fix] thrust switch / limits were wrong - fixed and read back'")
        p.log(f"   H1 GUID_OPTIONS now: {p.gp('GUID_OPTIONS')}  (expect 0)")
        p.climb_to(10)
        p.log("== H2: a rotation limit left at 0 BEFORE CH13 ON")
        p.ps("ATC_ACCEL_R_MAX", 0); p.tick(1); p.hit(13)
        p.log(f"   H2 ATC_ACCEL_R_MAX now: {p.gp('ATC_ACCEL_R_MAX')}  (expect 282459)")
        p.climb_to(10)
        p.log("== H3: a normal hit - GUID_OPTIONS must be 8 DURING it and back to 0 after")
        p.hit(13)
        p.log(f"   H3 GUID_OPTIONS after: {p.gp('GUID_OPTIONS')}  (expect 0)")
        p.log("   H3 expect in the script window: '[params] confirmed by the FC' after the hit")
        p.log("landing: PosHold, stick low")
        p.st[3] = 1300; t = time.time()
        while p.alt > 0.3 and time.time() - t < 90:
            p.tick(0.3)
        p.st[3] = 988; p.tick(4); p.st[9] = 1000; p.tick(3)
        p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
    elif args.what == "watch":
        # w1 (9 Dec 2026): watch_real.py --watch listen / on. Same order as the field test (guide section W5).
        p.log("== watch: take off, hover 20 m in PosHold, sticks middle (no button is ever needed for W2-W4)")
        p.arm(); p.climb_to(20)
        p.log("== W1: normal flying - expect NO impact noticed"); p.sticks(20); p.climb_to(20)
        p.log("== W2: small knocks - expect NO impact noticed")
        for k in ("gust", "nudge"):
            p.knock(k); p.climb_to(20)
        p.log("== W3: knocks - ball-roll / ball-pitch: short spike only; the rest - on: IMPACT -> GUIDED -> recover ->"
              " fly back -> POSHOLD; listen: noticed only, ArduPilot alone")
        for k in ("ball-roll", "ball-pitch", "ball-yaw", "bird", "hard", "snag"):
            p.knock(k); p.tick(6); p.climb_to(20)                       # 6 s: past the watch's 5 s cool-down
        p.log("== W4: a button hit (CH13 spin) - the watch must NOT take over; it only writes 'would have noticed'")
        if args.level:
            p.level(args.level)
        p.hit(13); p.tick(6); p.climb_to(20)
        p.log("== W5: hard knock, then TAKE OVER 0.5 s later (CH8 AltHold -> PosHold) - the script must let go")
        p.knock("hard", wait=0.5); p.st[8] = ALTHOLD; p.tick(0.5); p.st[8] = POSHOLD; p.tick(4)
        p.log(f"   after take-over: mode {p.mode}, height {p.alt:.1f} m"); p.tick(6)
        p.log("== W6: knock at 6 m (below 8 m) - noticed, NOT acting"); p.climb_to(6); p.knock("knock-low"); p.tick(2)
        p.log("landing: PosHold, stick low")
        p.st[3] = 1300; t = time.time()
        while p.alt > 0.3 and time.time() - t < 90:
            p.tick(0.3)
        p.st[3] = 988; p.tick(4); p.st[9] = 1000; p.tick(3)
        for n in ("SIM_SHOVE_X", "SIM_SHOVE_Y", "SIM_SHOVE_Z", "SIM_TWIST_X", "SIM_TWIST_Y", "SIM_TWIST_Z"):
            p.ps(n, 0)
        p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
    elif args.what == "watchhard":
        # w1 (10 Dec 2026): HARD unannounced hits, the size of your 6 Dec button hits. Hover 20 m, no button.
        p.log("== watchhard: take off, hover 10 m in PosHold, sticks middle - 5 HARD hits from outside, no button")
        p.arm(); p.climb_to(10)
        for k in ("tumble-spin", "tumble-roll", "tumble-pitch", "tumble-bird", "tumble-flip"):
            p.knock(k); p.tick(6); p.climb_to(10)                       # 6 s: past the watch's 5 s cool-down
        p.log("landing: PosHold, stick low")
        p.st[3] = 1300; t = time.time()
        while p.alt > 0.3 and time.time() - t < 90:
            p.tick(0.3)
        p.st[3] = 988; p.tick(4); p.st[9] = 1000; p.tick(3)
        for n in ("SIM_SHOVE_X", "SIM_SHOVE_Y", "SIM_SHOVE_Z", "SIM_TWIST_X", "SIM_TWIST_Y", "SIM_TWIST_Z"):
            p.ps(n, 0)
        p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode}")
    elif args.what == "dronehit":
        dronehit(p, Pilot(args.striker_conn))
    elif args.what == "dronehitbelow":
        dronehit(p, Pilot(args.striker_conn), below=True)
    elif args.what == "ballhit":
        ballhit(p)
    elif args.what == "hits":
        p.log("== hits: take off (CH9 arm, CH8 PosHold, stick up), hover 10 m, then the hit switches (spin first)")
        p.arm(); p.climb_to(10)
        if args.level:
            p.level(args.level)                          # d: right button first, like on the field
        p.hit(13)
        p.climb_to(10); p.hit(12)
        p.climb_to(10); p.hit(11)
        p.climb_to(6); p.st[13] = 1900; p.tick(3)
        p.log(f"   LOW test CH13 at 6 m: mode {p.mode} (expect POSHOLD = refused)"); p.st[13] = 1000; p.tick(2)
        p.climb_to(10); p.st[13] = 1900; p.log("PILOT CH13 ON, then TAKE OVER 1.0 s later: CH8 AltHold -> PosHold")
        p.tick(1.0); p.st[8] = ALTHOLD; p.tick(0.5); p.st[8] = POSHOLD; p.tick(4)
        p.log(f"   after take-over: mode {p.mode}, height {p.alt:.1f} m"); p.st[13] = 1000; p.tick(2)
        p.log("landing: PosHold, stick low")
        p.st[3] = 1300; t = time.time()
        while p.alt > 0.3 and time.time() - t < 90:
            p.tick(0.3)
        p.st[3] = 988; p.tick(4); p.st[9] = 1000; p.tick(3)
        p.log(f"END: {'ARMED' if p.armed else 'disarmed'} {p.mode}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["field", "gentle", "flip", "hits", "safety", "hitsafety", "watch", "watchhard", "dronehit", "dronehitbelow", "ballhit"])
    ap.add_argument("--level", default=None, choices=["easy", "medium", "hard"],
                    help="hits / watch: press this RIGHT button before the button hit(s). Leave out = level unchanged")
    ap.add_argument("--conn", default="tcp:127.0.0.1:5763", help="SITL SERIAL2 (MAVProxy has 5760, the script 5762)")
    ap.add_argument("--striker-conn", default="tcp:127.0.0.1:5773",
                    help="dronehit / dronehitbelow: the striker = a 2nd simulator started with -I1 (SERIAL2 = 5773)")
    ap.add_argument("--real-contact", action="store_true",
                    help="dronehit / dronehitbelow with mujoco_q250.py: MuJoCo makes the real touch, no added bump")
    main(ap.parse_args())
