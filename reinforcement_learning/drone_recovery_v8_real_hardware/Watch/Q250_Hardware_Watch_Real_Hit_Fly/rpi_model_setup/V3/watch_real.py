r"""
watch_real.py - hit_real g + THE WATCH: the Pi notices an impact NOBODY announced and the PPO recovers it
=====================================================================================================
Version w1 (10 Dec 2026) = hit_real.py version g (10 Dec 2026) + the watch. The button hits (CH11 flip / CH12 bird /
CH13 spin) work exactly as in g (PART 2 below). NEW: while you fly, the Pi checks every attitude reading.
A real knock (ball, line snag) -> GUIDED -> PPO + Option B -> fly back to where it was hit -> your PosHold.
No button. SAME file on the real drone and in SITL: only --conn / --baud differ.
Version 13 Dec 2026 (w1 + rescue h): the RESCUE (both the button hits and the watch) now uses the attitude-rule,
    the same change as hit_real.py version h. Nothing else changes (W8).

W0. WHAT IS NEW  (vs hit_real g - nothing else changes)
------------------------------------------------------------------------------------------------------
    | # | What                   | hit_real g                    | watch_real w1                            |
    |---|------------------------|-------------------------------|------------------------------------------|
    | 1 | who starts a recovery  | you, with a LEFT button       | buttons as before + THE WATCH (W2)       |
    | 2 | main loop              | every 0.02 s                  | every 0.01 s (sees every 50 Hz reading)  |
    | 3 | files                  | .csv, _steps.csv, .json       | + _watch.csv (every knock noticed)       |
    | 4 | autostart word file    | mode.txt                      | + watch.txt: listen (default) / on       |
    | 5 | bench --check          | buttons, buzzer, checks       | + the watch numbers, tilt it by hand     |
    Hit method and FF: as g (impact_check.py HIT = "rate", ATC_RATE_FF_ENAB stays 1).

W1. HOW TO RUN
------------------------------------------------------------------------------------------------------
    BENCH (Pi, props OFF) - tilt / twist the frame BY HAND:

    sudo systemctl stop throw hit watch

    cd ~/Q250_Hardware_Watch_Real_Hit_Fly

    MAVLINK20=1 python3 watch_real.py --check

    REAL DRONE by hand - listen first, on only after W5 steps R1-R3 pass:

    MAVLINK20=1 python3 watch_real.py --watch listen

    MAVLINK20=1 python3 watch_real.py --watch on

    SITL (3 windows, exactly like hit_real; your field FlightGear command unchanged):
      Window 2 - PowerShell, folder Q250_Hardware_Watch_Real_Hit_Fly\rpi_model_setup:

    py .\watch_real.py --watch on --conn tcp:127.0.0.1:5762 --baud 115200

      Window 3 - PowerShell, same folder (wait for "Pi READY"):

    py .\sim_pilot.py watch

    py .\sim_pilot.py hits

    py .\sim_pilot.py hitsafety

    (--watch listen in window 2 = the same knocks with ArduPilot ALONE - the comparison run.)

W2. THE WATCH  (one check per NEW attitude reading, 50 Hz)
------------------------------------------------------------------------------------------------------
    IMPACT = 3 readings IN A ROW (40 ms) over ANY of these:
    | Signal          | Limit   | Real 6 Dec, normal flying (FC log, | Real 6 Dec button hits |
    |                 |         | 853 s PosHold + AltHold)           |                        |
    |-----------------|---------|------------------------------------|------------------------|
    | roll/pitch rate | 5 rad/s | highest 3.67, 0 readings over      | up to 23.5 rad/s       |
    | yaw rate        | 6 rad/s | highest 2.94, 0 readings over      | up to 12.4 rad/s       |
    | tilt            | 50 deg  | highest 35.7, 0 readings over      | 115 - 150 deg          |
    On the ground (take-off / landing, <= 1 m): roll/pitch up to 6.4 - "on" never acts there (needs >= 8 m and
    in the air); "listen" may write one line at landing.
    1-2 readings only = "short spike": written to _watch.csv, NEVER acted on (ArduPilot already fixed it).
    A second trigger within 1 s = the SAME impact (counted once).
    It TAKES OVER only when ALL of these hold - else it writes "NOT acting: <reason>":
    | # | Needed                                              | Why                                        |
    |---|-----------------------------------------------------|--------------------------------------------|
    | 1 | --watch on (or watch.txt = on)                      | listen = write down only (default, safe)   |
    | 2 | armed, in the air, mode POSHOLD or LOITER           | never on the ground; hands back to it      |
    | 3 | height >= 8 m above home (= MIN_HEIGHT_M, as the    | room to recover; hover at 10 m like your   |
    |   | buttons)                                            | button hits                                |
    | 4 | throttle stick middle (1400-1600)                   | PosHold holds height when handed back      |
    | 5 | thrust switch OFF + limits confirmed by the FC      | guard B at arming, guard A after each hit  |
    | 6 | not within 5 s after a recovery or a button hit     | the recovery itself spins - not a new hit  |
    During a BUTTON hit it never takes over: it only writes "would have noticed button hit N after X ms".

W3. ONE WATCH RECOVERY  (t = 0 at the FIRST reading over a limit)
------------------------------------------------------------------------------------------------------
    | # | Time (SITL)   | Pi does                                                  | Printout             |
    |---|---------------|----------------------------------------------------------|----------------------|
    | 1 | 0 - 41 ms     | 3 readings over a limit = IMPACT                         | "IMPACT (tilt ...)"  |
    | 2 | +21 ms        | GUIDED (asked every 0.1 s, gives up after 1.5 s), limits | "-> GUIDED"          |
    |   |               | off, thrust switch ON - the SAME settings as a button hit |                      |
    | 3 | 0.1 - 1.0 s   | PPO levels -> height hold brakes (Option B), rescue < 3 m| "Watch N | IMPACT ..."|
    | 4 | 2 - 5 s       | settings back + CONFIRMED, fly back to the hit point     | "[return] back at..."|
    |   |               | (where it was 0.1 s BEFORE the knock, same height)       |                      |
    | 5 | then          | your POSHOLD, 2 long beeps, 5 s cool-down                | "back to you in ..." |
    | ! | any time      | CH8 to another mode = the script lets go at once          | "you took over"      |

W4. EXPECTED RESULT  (10 Dec 2026, THIS file)
------------------------------------------------------------------------------------------------------
    A. SITL (firmware 1e001fa0, q250.json, your filters, your sim_pilot.py), py .\sim_pilot.py watch at 20 m:
    | Step | Knock (SIM_TWIST / SIM_SHOVE)  | --watch listen (ArduPilot alone)  | --watch on                       |
    |------|--------------------------------|-----------------------------------|----------------------------------|
    | W1   | 20 s full roll/pitch/yaw stick | 0 noticed                         | 0 noticed                        |
    | W2   | gust (side push), nudge        | 0 noticed, 0.0 m                  | 0 noticed, 0.0 m                 |
    | W3   | ball-roll / ball-pitch ~17 r/s | short spike, 0.1 m                | short spike, OR (on the edge)    |
    |      |   for 10 ms                    |                                   | IMPACT + recovered, 0.2 m        |
    |      | ball-yaw ~19 rad/s             | noticed, 0.0 m                    | recovered 1.0 s, back 2.0 s, 0.3m|
    |      | bird (3 axes)                  | noticed, 0.1 m                    | recovered 0.5 s, back 3.4 s, 0.2m|
    |      | hard ~26 rad/s                 | noticed, 0.3 m                    | recovered 0.2 s, back 4.1 s, 0.2m|
    |      | snag (nose up + pulled down)   | noticed, 0.1 m                    | recovered 0.3 s, back 4.0 s, 1.0m|
    | W4   | button CH13 spin               | "would have noticed ... 2.1 s"    | NO watch take-over               |
    | W5   | hard knock + CH8 0.5 s later   | -                                 | "you took over" - lets go        |
    | W6   | hard knock at 6 m              | NOT acting: height                | "NOT acting: height 5.8 m < 8 m" |
    Every IMPACT: noticed 31-42 ms after the first reading, GUIDED 21-23 ms later.
    py .\sim_pilot.py watchhard (HARD hits, a push lasting 300 ms, hover 10 m, no button):
    | Hit          | Peak tilt | --watch listen: lost | --watch on: lost | recovered in | back at the spot in |
    |--------------|-----------|----------------------|------------------|--------------|---------------------|
    | tumble-spin  | 6 deg     | 0.0 m                | 0.4 m            | 0.98 s       | 2.0 s               |
    | tumble-roll  | 167 deg   | 1.3 m                | 0.9 m            | 0.52 s       | 4.7 s               |
    | tumble-pitch | 167 deg   | 2.8 m                | 2.3 m            | 0.88 s       | 7.1 s               |
    | tumble-bird  | 80 deg    | 0.2 m                | 0.1 m            | 1.42 s       | 4.5 s               |
    | tumble-flip  | 168 deg   | 1.8 m                | 1.4 m            | 0.76 s       | 3.0 s               |
    One run each (10 Dec): PPO lost a little less on the rollovers - repeat 3-5 times before it goes in the thesis.
    py .\sim_pilot.py hits --level easy / medium / hard with --watch on: all 9 button hits as g (spin turns =
    planned, flip tilt 175-180 deg, all recovered + back), "would have noticed" bird / flip after 80-101 ms;
    LOW test REFUSED, take-over lets go, the watch never took over. hitsafety: H1 / H2 fixed, H3 GUID_OPTIONS 0.
    My SITL spins only ~6 rad/s, so the spin is noticed late (2.1 s). Your SITL and real drone: ~11-12 rad/s.
    B. REAL 6 Dec readings through THIS watch code (the Pi's own 50 Hz step log of the 9 button hits):
    | Hit                       | Would be noticed after (from the hit start)  | Because of      |
    |---------------------------|----------------------------------------------|-----------------|
    | flip easy / medium / hard | 125 / 146 / 147 ms                           | roll/pitch rate |
    | bird easy / medium / hard | 125 / 145 / 143 ms                           | roll/pitch rate |
    | spin easy / medium / hard | 246 / 243 / 284 ms                           | yaw rate        |
    HONEST READING: in SITL ArduPilot ALONE caught every knock (<= 0.3 m). The watch did not lose less (snag 1.0 m
    with it vs 0.1 m without). What it proves is the CHAIN: unannounced knock -> noticed in 41 ms -> PPO in
    control 21 ms later -> back at the hit point. Big tumbles = the button hits.

W5. REAL DRONE ORDER  (one step per flight day; next step only when this one passes)
------------------------------------------------------------------------------------------------------
    | #  | Do                                                 | Pass when                                |
    |----|----------------------------------------------------|------------------------------------------|
    | R1 | bench --check, props OFF: tip the frame past 50    | "[watch] WOULD NOTICE an impact"; slow   |
    |    | deg quickly, and twist it fast by hand              | tilt under 50 deg: nothing               |
    | R2 | --watch listen, a full battery of NORMAL flying    | _watch.csv: 0 "flying" lines while in    |
    |    | (PosHold, your usual sticks, no buttons)           | the air. Any = do NOT go on - send files |
    | R3 | --watch listen + your button hits                  | "would have noticed button hit N" for    |
    |    |                                                    | every hit (real 6 Dec data: 125-284 ms)  |
    | R4 | --watch on at 20 m: line snag with a weak link     | IMPACT -> recovered -> back -> POSHOLD   |
    |    | (thin thread, tied BELOW the props)                |                                          |
    | R5 | --watch on at 20 m: soft foam ball, prop guards on | IMPACT or "short spike" - both are right |

W6. OUTPUTS  (runs/watch_real/, written after EVERY hit / impact)
------------------------------------------------------------------------------------------------------
    | File                          | Holds                                                           |
    |-------------------------------|-----------------------------------------------------------------|
    | watch_real_<date>.csv         | one line per button hit (as hit_real g) AND per watch recovery: |
    |                               | trigger, detect_ms, fc_detect_ms, guided_ms, peak rate / tilt,  |
    |                               | height lost, recovered_s, drift, back, ended                    |
    | watch_real_<date>_steps.csv   | 50 Hz steps; a watch recovery also has phase "before" = the 1 s |
    |                               | BEFORE the knock (t < 0), so you see the knock itself           |
    | watch_real_<date>_watch.csv   | EVERY knock noticed: short spikes, IMPACTs acted on or not (and |
    |                               | why not), "would have noticed" during button hits               |
    | watch_real_<date>.json        | settings (watch limits, hit, rate_ff) + all of the above        |

W7. AUTOSTART  (watch.service - like hit.service; only ONE of throw / hit / watch may be enabled)
------------------------------------------------------------------------------------------------------
    WorkingDirectory=/home/jlukas/Q250_Hardware_Watch_Real_Hit_Fly (its own folder; hit / throw keep theirs)
    ExecStart=/usr/bin/python3 -u watch_real.py (no --watch: it reads watch.txt, no file = listen)
    Printout: runs/watch_console.log.  Listen day: echo listen > watch.txt   On day: echo on > watch.txt

W8. 13 DEC 2026: THE RESCUE USES THE ATTITUDE-RULE  (same change as hit_real.py version h)
------------------------------------------------------------------------------------------------------
    Why: the 12 Dec real hard flips - the old rescue (50 Hz turn-rate commands + a 15% / 100% thrust switch) held
    the motors at max AND min, the drone rocked, hit 9 stopped 0.4 m off the ground, hit 11 crashed.
    | What               | w1 (10 Dec)                                | THIS file (13 Dec)                          |
    |--------------------|--------------------------------------------|---------------------------------------------|
    | rescue command     | rate-rule, full=True (button hit + watch)  | attitude-rule (angle target; ArduPilot's    |
    |                    |                                            | 400 Hz loop turns it) - button hit + watch  |
    | rescue thrust      | hover while tilted, then 100%              | hover x (1 + 0.25 x falling m/s) / cos(tilt)|
    | rescue ends when   | tilt < 30 and climbing > 0.3 m/s           | tilt < 30 and falling < 1 m/s (watch: once  |
    |                    |                                            | GUIDED is accepted)                         |
    | PPO, the watch,    | -                                          | unchanged                                   |
    | hits, fly-back     |                                            |                                             |
    .json: "version": "w1 + rescue h (13 Dec 2026)", "base": "hit_real h (13 Dec 2026)".
    TESTS 13 Dec (firmware 1e001fa0, q250.json, round1_final, your sim_pilot.py, --watch on):
    | Setup              | Test                                | Result                                         |
    |--------------------|-------------------------------------|------------------------------------------------|
    | FlightGear setup   | sim_pilot.py watch (W1-W6, 20 m)    | as W4: 0 noticed W1/W2; ball-roll/pitch spike  |
    |                    |                                     | only; ball-yaw / bird / hard / snag TOOK OVER, |
    |                    |                                     | lost 0.3 / 0.2 / 0.2 / 1.5 m; W4 "would have   |
    |                    |                                     | noticed"; W5 lets go; W6 NOT acting (6.0 m)    |
    | FlightGear setup   | sim_pilot.py watchhard (10 m)       | 5/5 TOOK OVER, lost 0.4 / 1.0 / 2.1 / 0.4 /    |
    |                    |                                     | 1.6 m, all back (w1 10 Dec: 0.4/0.9/2.3/0.1/1.4)|
    | FlightGear setup   | sim_pilot.py hits --level hard      | spin / bird / flip recovered + back; the flip  |
    |                    |                                     | (2.47 turns) went into a REAL rescue: lowest   |
    |                    |                                     | 4.75 m, levelled, back; LOW REFUSED; take-over |
    | MuJoCo             | sim_pilot.py ballhit --real-contact | 4 TOOK OVER (tennis-side-10: spike only), lost |
    |                    |                                     | 0.1 m or less, all back                        |
    | MuJoCo             | sim_pilot.py dronehitbelow          | 9 touches, 5 TOOK OVER (arm-5/7/8, edge-5/7),  |
    |                    |   --real-contact                    | lost 0.2 m or less, all back                   |
    | both, forced       | rescue limit raised on purpose so   | FlightGear watchhard 5/5 and button hits 2/2,  |
    |                    | EVERY recovery is a rescue          | MuJoCo striker 6/6: "[rescue] ... fall stopped"|
    |                    |                                     | then GUIDED hold, all back in POSHOLD          |

=====================================================================================================
PART 2 - THE BUTTON HITS: hit_real g header, unchanged (except the rescue: W8). Read "hit_real.py" as "watch_real.py",
~/Q250_Hardware_Hit_Fly as ~/Q250_Hardware_Watch_Real_Hit_Fly and runs/hit_real/ as runs/watch_real/. Section 7 / 8 numbers are the old LEAD-hit SITL results.
=====================================================================================================

0. SETTINGS AT THE TOP (change here only)
------------------------------------------------------------------------------------------------------
    | Setting      | Value                | Meaning                                                      |
    |--------------|----------------------|--------------------------------------------------------------|
    | HIT_CH       | 11 flip, 12 bird,    | LEFT buttons -> hit type (ON above 1700)                     |
    |              | 13 spin              |                                                              |
    | LEVEL_CH     | 14 easy, 15 medium,  | RIGHT buttons -> hit size (d, 17 Nov). The last one pressed  |
    |              | 16 hard              | stays until you press another. Start = --level (easy)        |
    | MIN_HEIGHT_M | 8                    | m above home: refuse a hit below this (hover at 10 m)        |
    | CUT_HEIGHT_M | 5                    | m: stop the hit early if it could not brake above this       |
    | RESCUE_M     | 3                    | m: below this (braking included) the rule rescues at full    |
    |              |                      | thrust - the hit then counts as FAILED                       |
    | RETURN_MAX_S | 30                   | e: s to fly BACK to the hit point; then handed to you anyway |
    | RETURN_OK_M  | 1.0                  | e: m from the hit point that counts as 'back'                |
    | MIN_VOLT     | 14.4                 | V in the air under load (4S, 3.6 V per cell)                 |

1. HOW TO RUN  (Pi, folder Q250_Hardware_Hit_Fly)
------------------------------------------------------------------------------------------------------
    FIELD: AUTOSTART, no laptop (section 12). Battery in -> the Pi starts hit_real.py by itself ->
    start tune + 1 HIGH beep (= hit_real, level easy) -> fly. Printout: runs/hit_console.log.

    BY HAND (bench / SITL): stop BOTH services first - only ONE program may use the port:

    sudo systemctl stop throw hit

    cd ~/Q250_Hardware_Hit_Fly

    MAVLINK20=1 python3 hit_real.py --check        (bench: link, the 6 buttons, buzzer - never arms, never moves)

    MAVLINK20=1 python3 hit_real.py                (PPO + Option B; starts at easy, change level with the right buttons)

    MAVLINK20=1 python3 hit_real.py --level medium (only sets the STARTING level - the right buttons still change it)

    MAVLINK20=1 python3 hit_real.py --mode attitude-rule   (the rule, for comparison - same hits)

    MAVLINK20=1 = "the FC talks MAVLink 2" (5 Dec): without it the beeps can be silent for a whole run.
    hit.service sets it for the autostart (Environment=MAVLINK20=1).

    SITL test (WSL, simulator running): add --conn tcp:127.0.0.1:5762 --baud 115200 - the ONLY difference.
    After the session: the autostart you chose for the day starts again at the next power-up (section 12).

2. THE BUZZER  (same tunes as throw_real.py)
------------------------------------------------------------------------------------------------------
    | You hear          | Means                                            | Do                            |
    |-------------------|--------------------------------------------------|-------------------------------|
    | 1 long + 1 short  | Pi started (the 2nd short of the PPO tune is cut | wait for the high beep(s)     |
    |                   | by the high beep - PPO and rule sound the same)  |                               |
    | THEN 1 HIGH beep  | ...and it is HIT_REAL (level easy). throw_real    | take off yourself, PosHold    |
    |                   | never plays this - no high beep = THROW service  |                               |
    | 3 short beeps     | checks passed - the hit starts NOW               | hands off the sticks (middle) |
    | 2 long beeps      | REFUSED (see printout) or hit ended / you took   | read the console later        |
    |                   | over                                             |                               |
    | 1 / 2 / 3 HIGH    | level set: easy / medium / hard (right buttons)  | then press a left hit button  |
    | short beeps       |                                                  |                               |

3. ONE HIT  (you fly; the Pi only acts between your switch and the hand-back)
------------------------------------------------------------------------------------------------------
    | # | Who      | Does                                                      | Script                       |
    |---|----------|-----------------------------------------------------------|------------------------------|
    | 1 | You      | take off, climb to 10 m, CH8 POSHOLD, sticks middle       | WAIT (prints height)         |
    | 2 | You      | RIGHT button = level (CH14 easy/CH15 medium/CH16 hard)    | 1/2/3 HIGH beeps, '[level]'  |
    | 2b| You      | then ONE LEFT button (CH11 flip / CH12 bird / CH13 spin)  | checks -> 3 short beeps      |
    | 3 | Pi       | GUIDED; hit = spin the drone N turns (rotation limits off)| "HIT flip easy 1.6 turns"    |
    | 4 | Pi       | recovery: PPO levels -> height hold brakes the fall        | 50 Hz, Option B              |
    |   |          |  (attitude-rule: the rule does both)                       |                              |
    | 5 | Pi       | e: FLIES BACK to the hit point (same spot, same height),    | "[return] flying back ..."   |
    |   |          |    max 2 m/s sideways, 1.5 m/s up/down, sits still 2 s     | "[return] back at the hit    |
    |   |          |    (not back in 30 s -> step 6 anyway, 2 long beeps)       |  point in 6.3 s"             |
    | 6 | Pi       | back to YOUR mode (POSHOLD) right there, 2 long beeps      | "back to you in POSHOLD"     |
    | 7 | You      | next hit: right button (level), left button (hit)          | result line, files saved     |
    | ! | You      | CH8 to any mode at ANY step = the script lets go at once   | "you took over"              |

4. CHECKS WHEN A HIT SWITCH GOES ON  (all must pass, else "REFUSED: ..." + 2 long beeps)
------------------------------------------------------------------------------------------------------
    | # | Check                  | Needed                        | Why                                      |
    |---|------------------------|-------------------------------|------------------------------------------|
    | 1 | armed, flying          | landed_state "in air"         | never hits a drone on the ground         |
    | 2 | your mode              | POSHOLD or LOITER             | the Pi hands back to this mode           |
    | 3 | height above home      | >= MIN_HEIGHT_M (8 m)         | hover at 10 m (section 8)                |
    | 4 | sticks                 | throttle 1400-1600 (middle)   | PosHold holds height when handed back    |
    | 5 | GPS / EKF              | 3D fix >= 5 sats, EKF GPS     | GUIDED hold needs a position             |
    | 6 | battery                | >= 14.4 V (under load)        | enough thrust to brake                   |
    | 7 | centre                 | <= FIELD_R_M (30 m) from where| safety net only (f: you choose a safe    |
    |   |                        | you ARMED                     | spot by eye; section 13)                 |

5. TAKE OVER / ABORT  (any time)
------------------------------------------------------------------------------------------------------
    | You do / happens                | Result                                                      |
    |---------------------------------|-------------------------------------------------------------|
    | CH8 to ANOTHER position, e.g.   | the script stops at once, puts the parameters back - YOU fly |
    |  AltHold, then back to PosHold  |  (CH8 is still on PosHold, so it must MOVE to be seen)       |
    | CH7 (disarm)                    | motors off (ArduPilot) - only if it is about to hit something |
    | hit switch OFF during the hit   | NOT an abort (the hit is 0.5-4 s); use CH8                   |
    | could not brake above 5 m       | hit stopped early ("cut"), recovery starts at once          |
    | would go below 3 m              | RESCUE: rule at full thrust until upright + not falling,    |
    |                                 | then GUIDED hold; the hit counts as FAILED (13 Nov b fix)   |
    | not calm 8 s after the hit      | GUIDED hold anyway (ArduPilot levels it)                     |

6. OUTPUTS  (runs/hit_real/, written + flushed after EVERY hit)
------------------------------------------------------------------------------------------------------
    hit_real_<date>.csv        one line per hit: type, level, turns, impact_s, peak rate/tilt, height before,
                               lowest, height lost, b_handover_s, recovered_s, rescued, ended
    hit_real_<date>_steps.csv  every 50 Hz step: phase (hit / ppo / hold-brake / rule / rescue / hold), tilt,
                               rate, height above home, speeds, p q r
    hit_real_<date>.json       settings + every hit.          + the FC's own .bin log (Mission Planner)

7. EXPECTED  (SITL 12 Nov 2026: SITL 1e001fa0, q250.json, sensor 2 cm off-centre, THIS script with your
   switches - CH9 arm, CH8 PosHold, CH11/12/13 - hover 30 m; guide "Q250 Recovery Option B")
------------------------------------------------------------------------------------------------------
    | Hit           | PPO + Option B: height lost        | attitude-rule | After the hit               |
    |---------------|------------------------------------|---------------|-----------------------------|
    | flip          | easy 4.2 / medium 6.3 / hard 6.4 m | hard 4.5 m    | GUIDED hold 10 s, then back |
    | bird          | easy 3.8 / medium 11.5 / hard 5.1 m| hard 0.6 m    | to POSHOLD every time       |
    | spin          | easy 3.6 / medium 3.8 / hard 4.3 m | hard 0.4 m    |                             |
    All 12 recovered (9 PPO + 3 rule), no rescue. Also tested: CH11 at 15 m -> "REFUSED: height ...";
    take-over (CH8 AltHold -> PosHold 1 s into the recovery) -> "you took over (ALT_HOLD) - the script lets go".
    Same hits in impact_check.py (12 per method, battery 15.3 V): PPO alone 5/12 (avg 14.0 m lost), PPO + Option B
    12/12 (avg 6.6 m, worst 14.7 m), attitude-rule 12/12 (avg 2.7 m).

8. VERSION b (13 Nov 2026): RESCUE FIX + 10 m SETTINGS  (your field rule: no 30 m; full story: hit_real guide)
------------------------------------------------------------------------------------------------------
    | Change            | a (12 Nov)                             | b (13 Nov)                               |
    |-------------------|----------------------------------------|------------------------------------------|
    | rescue ends when  | spin < 1.2, tilt < 30, |vertical| < 1  | tilt < 30 and climbing (> 0.3 m/s up)   |
    |                   | m/s -> never under full thrust (climbs)| -> full thrust off, ArduPilot GUIDED hold|
    | MIN / CUT / RESCUE| 20 / 12 / 6 m (for 30 m)               | 8 / 5 / 3 m (for 10 m)                   |
    SITL 13 Nov (SITL 1e001fa0, q250.json, battery 15.3 V, sensor 2 cm off), hover 10 m, PPO + Option B,
    THIS version b, levels easy + medium: 18 hits + 3 in the sim_pilot.py check = 21 hits:
    | Hit   | Height lost  | Lowest point | Result                                                         |
    |-------|--------------|--------------|----------------------------------------------------------------|
    | spin  | 3.3 - 4.4 m  | >= 6.0 m     | 7/7 recovered                                                  |
    | bird  | 3.8 - 6.1 m  | >= 4.0 m     | 3 recovered, 4 rescued                                         |
    | flip  | 3.6 - 6.1 m  | >= 4.3 m     | 5 recovered, 2 rescued                                         |
    | All   |              | >= 4.0 m     | 15 recovered, 6 rescued, 0 ground contact; after a rescue never |
    |       |              |              | more than 1.8 m above the start height (version a: 243 m)      |
    Rescue test (RESCUE_M raised to 6 m to force it): 4 rescues, all ended at 5.9 - 7.1 m, back to POSHOLD.
    Real drone at 10 m: CH13 spin (easy -> hard) first; bird / flip only when the real spin losses match the
    simulator (3-5 m); hard bird / flip came closest to the ground (3.2 m) - leave them out at 10 m.

9. VERSION c (16 Nov 2026): THE 14 NOV GUARDS, AND A 10 x 10 m FIELD
------------------------------------------------------------------------------------------------------
    Version b wrote GUID_OPTIONS / the rotation limits ONCE and never read them back - the same hole that
    caused the 14 Nov throw fly-away (throw_real version f). Guards A and B from throw_real version g are
    now here. C (READY sends 0) and D (motor watchdog) do not apply: there is no hand-held READY state and
    the drone is already flying on purpose.
    | Guard | What it does                                                   | What you see                  |
    |-------|----------------------------------------------------------------|-------------------------------|
    | A     | EVERY parameter write is repeated every 0.1 s until the FC      | [params] confirmed by the FC  |
    |       | echoes it (ParamKeeper); after every hit the script waits for   | ... or [params] NOT CONFIRMED |
    |       | the confirmation (3 s) before it lets go                        | + 2 long beeps                |
    | B     | At EVERY hit switch ON: read GUID_OPTIONS + the limits FROM THE | [fix] thrust switch / limits  |
    |       | FC, repair + read back if wrong, REFUSE the hit if it will not  | were wrong - fixed and read   |
    |       | confirm                                                         | back  /  REFUSED: ...         |
    Your field is 10 x 10 m (16 Nov), so two new numbers:
    | Number        | Value | Means                                                                        |
    |---------------|-------|------------------------------------------------------------------------------|
    | FIELD_R_M     | 5.0 m | the spot where you START the script is the middle of the field. A hit further  |
    |               |       | than this from it is REFUSED (f, 5 Dec: where you ARM, and 30 m - s. 13)       |
    | DRIFT_MAX_M   | 4.0 m | drift from the HIT POINT. Past this the 10 s GUIDED hold is skipped and the    |
    |               |       | drone is handed back to your mode as soon as it is level, so you can fly back  |
    | DRIFT_WARN_M  | 2.5 m | only printed: "[drift] 2.8 m from the hit point"                               |
    The drone is NOT handed back while it is still tumbling: PPO recovers better than a mid-tumble mode
    change would. The drift limit shortens the hold, it does not interrupt the recovery.
    New columns in the .csv / .json: drift_m, drift_abort.
    Reference drift (real throws, 15 Nov): 0.45 - 6.6 m. A hit at 10 m has more momentum, so expect more.
    What version c does NOT change: the hit itself, the recovery, Option B, the rescue, the levels.

10. VERSION d (17 Nov 2026): LEVEL FROM THE RADIO  (Jumper Bumblebee: 3 left buttons + 3 right buttons)
------------------------------------------------------------------------------------------------------
    | Buttons    | Channels                       | Does                                                 |
    |------------|--------------------------------|------------------------------------------------------|
    | LEFT 3     | CH11 flip, CH12 bird, CH13 spin| start a hit (same as before)                         |
    | RIGHT 3    | CH14 easy, CH15 medium,        | set the hit size. 1 / 2 / 3 high beeps confirm it.   |
    |            | CH16 hard                      | It stays set until you press another right button.   |
    One hit = press a RIGHT button (hear the beeps), then a LEFT button.
    --level only chooses the level the script STARTS with. The right buttons are ignored during a hit.
    Every hit's level is saved in its own result line, so a session can mix levels.
    On the drone: RC14_OPTION, RC15_OPTION, RC16_OPTION must be 0 (do nothing) - check in Mission Planner.
    Also fixed: --check (bench) crashed in version c - it called the checks the old way. It now reads the
    thrust switch but never writes to the FC, as the bench test promises.

11. VERSION e (17 Nov 2026): IT FLIES BACK TO WHERE IT WAS HIT
------------------------------------------------------------------------------------------------------
    Before (a-d): after the recovery the drone held a 10 s GUIDED hold WHEREVER IT HAD SLID TO, then was handed
    back to you there - lower than before (PPO), or 6-8 m higher (after a rescue), and metres away. Nothing
    brought it back; FIELD_R_M (5 m) only refuses the NEXT hit, it never moves the drone.
    Now (e): the 10 s hold is replaced by a flight back to the exact spot of the hit (position AND height):
    | Number         | Value   | Means                                                                    |
    |----------------|---------|--------------------------------------------------------------------------|
    | RETURN_SPEED   | 2 m/s   | sideways speed back (the same law as impact_check.py fly_back)           |
    | RETURN_VZ      | 1.5 m/s | up / down speed back - so after a rescue it comes DOWN to the hit height |
    | RETURN_OK_M    | 1.0 m   | this close to the hit point, slower than 0.5 m/s and level = "back"      |
    | RETURN_STILL_S | 2 s     | sits still at the hit point this long, then POSHOLD = yours              |
    | RETURN_MAX_S   | 30 s    | not back by then -> handed to you anyway + 2 long beeps                  |
    Removed: HOLD_S (the 10 s hold) and DRIFT_MAX_M (it only shortened that hold). FIELD_R_M stays.
    New result columns: returned, return_s, back_err_m. Printout: "| back YES 6.3 s" or "| back NO".
    New _steps.csv columns (at the END, old columns unchanged): north_m, east_m = where it is vs the hit point.
    Order inside one hit is unchanged up to the end of the recovery: hit -> PPO -> height hold -> (rescue)
    -> thrust switch put back and CONFIRMED -> fly back -> your POSHOLD.
    e (18 Nov 2026) - four small fixes from the last review, same behaviour otherwise. The .json says
    "e (18 Nov 2026)"; the DATE tells it apart from "e (17 Nov 2026)" (same idea as throw_real g2):
    | Fix | 17 Nov                                        | 18 Nov                                        |
    |-----|-----------------------------------------------|-----------------------------------------------|
    | 1   | 'back' needed tilt < 10 deg - in wind the     | 'back' = within 1 m + slower than 0.5 m/s     |
    |     | drone leans to hold still -> 'back NO' at 30 s| (tilt no longer counts)                        |
    | 2   | 2 m/s per axis -> 2.8 m/s on a diagonal       | 2 m/s in ANY direction (as written above)     |
    | 3   | CH8 during the fly-back saved as 'recovered'  | saved as 'you took over (fly-back)'           |
    | 4   | link lost while you stop the script -> crash, | still saves the logs, prints [exit] ...        |
    |     | logs not saved                                |                                               |
    | 5   | start tune only (same as throw_real)          | start tune + 1/2/3 high beeps = the level, so  |
    |     |                                               | you can HEAR it is hit_real (autostart, s. 12)|

12. AUTOSTART FOR THE FIELD (18 Nov 2026) - like throw_real, no laptop, no tmux
------------------------------------------------------------------------------------------------------
    /etc/systemd/system/hit.service runs  python3 -u hit_real.py  at boot (Conflicts=throw.service:
    the two can never run together - one serial port). You choose the job of the day AT HOME:
    | Day        | Commands (Pi, at home)                                      | Start sound in the field      |
    |------------|-------------------------------------------------------------|-------------------------------|
    | HIT day    | sudo systemctl disable --now throw                          | 1 long + 1 short, then 1 HIGH |
    |            | sudo systemctl enable hit                                   |                               |
    | THROW day  | sudo systemctl disable --now hit                            | 1 long + 2 short only         |
    |            | sudo systemctl enable throw                                 |                               |
    | check      | systemctl is-enabled throw hit                              | one 'enabled', one 'disabled' |
    f (5 Dec): the centre for the 5 m check is where you ARM (section 13). Arm on your marker.
    Crash / no GPS yet -> systemd starts it again after 5 s. Printout: runs/hit_console.log (read at home:
    grep -a "Hit \|REFUSED\|level\|return" runs/hit_console.log | tail -n 40).
    systemctl stop hit = Ctrl+C: parameters put back + confirmed, files saved. Pulling the battery loses
    nothing either: the files are written after EVERY hit, and the parameters are confirmed after every hit.

13. VERSION f (5 Dec 2026): THE FIELD CIRCLE IS CENTRED WHERE YOU ARM, AND IS 30 m
------------------------------------------------------------------------------------------------------
    Field test 5 Dec: 13 presses, 9 REFUSED "within 5 m of the start point" (5.5 - 14.4 m) although you
    hovered over your marker. The centre was saved when the script STARTED = the first GPS position
    (battery put in indoors and carried out; the first GPS fix is also a few metres off).
    | What               | e (18 Nov)                              | f (5 Dec)                                |
    |--------------------|-----------------------------------------|------------------------------------------|
    | centre of the      | where the script started (first GPS fix)| where you ARM (CH9). Every new arming     |
    | circle             |                                         | moves it (land on the marker, re-arm)    |
    |                    |                                         | Before the first arming: the start spot  |
    | printout           | -                                       | "[centre] armed here - this spot is now  |
    |                    |                                         | the centre of the 30 m circle"           |
    | WAIT line          | ... | height 17.2 m | ...               | ... | height 17.2 m | centre 3.4 m | ...  |
    | refusal text       | within 5 m of the start point (7.0 m)   | within 30 m of the centre (35.0 m)       |
    | FIELD_R_M          | 5 m - you cannot judge 5 m from the     | 30 m - YOU choose a safe spot by eye; the|
    |                    | ground at 10-17 m (5 Dec: 9 refusals at | check only stops a hit if something is   |
    |                    | 5.5 - 14.4 m)                           | badly wrong (GPS jump, drifted far away) |
    Keep about 25-30 m of open space around the spot where you start a hit: the real easy flip (5 Dec)
    slid 19 m before it flew back. The fly-back target is still the HIT point of THAT hit (spot =
    link.pos at the start of every one_hit), never the arming point: hit at A -> back to A, move to B,
    hit at B -> back to B (5 Dec real: 0.22 m and 0.13 m from two different hit points).
    Nothing else changes: the hit, the recovery, the fly-back, every other check.
    SITL check: your usual  py .\sim_pilot.py hits --level easy  and  py .\sim_pilot.py hitsafety .

14. VERSION g (10 Dec 2026): THE RATE HIT KEEPS THE RATE FEED-FORWARD (FF) ON
------------------------------------------------------------------------------------------------------
    impact_check.py HIT = "rate" (7 Dec) fixes the flip that never went upside down (6 Dec real: tilt 119-123 deg).
    But f switched ATC_RATE_FF_ENAB to 0 during EVERY hit - right for the old "lead" hit only. Rate hit + FF 0:
    ArduPilot only slowly catches up with the spin asked, and yaw is the weak axis -> the SPIN never finished.
    | What                      | f + rate (FF 0 during the hit)          | g + rate (FF never touched)          |
    |---------------------------|-----------------------------------------|--------------------------------------|
    | ATC_RATE_FF_ENAB          | 0 during the hit, your 1 back after     | stays at your 1 (lead hit: as f)     |
    | your SITL 10 Dec, spin    | turns 1.04/1.78 in 3.37 s, peak 2.13    | -                                    |
    | my SITL 10 Dec, spin      | turns 1.06/1.45 in 2.76 s, peak 2.75    | easy 1.45/1.44, medium 1.84/1.83,    |
    |                           |   (cut by the time cap - NOT a spin)    | hard 2.85/2.85, peak 6.1-6.5         |
    | my SITL 10 Dec, flip      | -                                       | easy / medium / hard: tilt 175 / 178 |
    |                           |                                         | / 177 deg = upside down, lost 4.8 /  |
    |                           |                                         | 3.1 / 4.8 m from 10.4 m              |
    | my SITL 10 Dec, bird      | -                                       | 0.75/0.74, 1.01/0.98, 1.32/1.28,     |
    |                           |                                         | lost 2.5 / 2.1 / 2.6 m               |
    SITL 10 Dec = THIS file (g), firmware 1e001fa0, q250.json, your sim_pilot.py: hits --level easy / medium /
    hard and hitsafety. All 12 hits + 3 hitsafety hits recovered and flew back, 0 rescues; LOW test REFUSED,
    take-over "you took over", H1 / H2 "[fix] ... read back", H3 GUID_OPTIONS 0 after. The .json now also
    saves "hit" (rate / lead), "rate_ff" (your FC value) and "ff_off_during_hit" (g + rate: false).
    Mission Planner: ATC_RATE_FF_ENAB stays 1 (your drone: 1). Nothing else changes.
    How to read a hit: turns X/Y with X about Y = the hit happened. Flip: peak_tilt_deg in the .csv above
    170 = it went upside down (about 120 = the 6 Dec problem).
"""

import argparse
import csv
import datetime
import json
import math
import os
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np

import impact_check as ic
import throw_real as tr
from ap_link import RateKeeper, M

HIT_CH = {11: "flip", 12: "bird", 13: "spin"}
LEVEL_CH = {14: "easy", 15: "medium", 16: "hard"}   # d (17 Nov): right-hand buttons on the Bumblebee
TUNE_LEVEL = {"easy": b"MFT240L8O7e", "medium": b"MFT240L8O7eP8e", "hard": b"MFT240L8O7eP8eP8e"}   # 1 / 2 / 3 high beeps
MIN_HEIGHT_M = 8.0         # m above home: refuse below (b: hover at 10 m - your field rule; SITL section 8)
CUT_HEIGHT_M = 5.0         # m: stop the hit early if braking could not stop above this (a: 12 for 30 m)
RESCUE_M = 3.0             # m: rescue (13 Dec: attitude-rule) if it would pass this even braking (a: 6 for 30 m)
                           # 13 Dec: rescue ends once upright (tilt < 30) and falling < 1 m/s (tr.VZ_OK); GUIDED hold takes over
RETURN_MAX_S = 30.0        # e (17 Nov): s to fly back to the hit point; not back by then -> handed back to you anyway
RETURN_SPEED = 2.0         # e: m/s sideways while flying back   (same as impact_check.py fly_back)
RETURN_VZ = 1.5            # e: m/s up / down while flying back  (same as fly_back)
RETURN_GAIN = 0.8          # e: speed command = 0.8 x distance, capped by the two above (same as fly_back)
RETURN_OK_M = 1.0          # e: m from the hit point = 'back' (fly_back uses 0.5 in SITL; real GPS needs ~1)
RETURN_STILL_S = 2.0       # e: s it must sit still at the hit point before it is handed back to you
RECOVER_MAX_S = 8.0        # s: not calm by then -> GUIDED hold anyway
MIN_VOLT = 14.4            # V in the air under load (4S)
FIELD_R_M = 30.0           # f (5 Dec): m. A hit further than this from where you ARMED is REFUSED. A safety net only:
                           #   you choose a safe spot by eye (c, 16 Nov: 5 m from the start point - too tight).
DRIFT_WARN_M = 2.5         # c: m - printed once as a warning, nothing else happens (e: it flies back anyway)
PILOT_MODES = ("POSHOLD", "LOITER")
STICK_MID = (1400, 1600)   # throttle stick in the middle (PosHold holds height)
HZ = 50.0
OUT = Path("runs") / "watch_real"
WATCH_FILE = "watch.txt"   # w1: field autostart without a laptop: 'listen' or 'on' (no file = listen)
# ---- w1 (9 Dec 2026): THE WATCH - notices a hit nobody announced (section W2). Numbers from your 6 Dec flight log:
WATCH_PQ = 5.0             # rad/s roll/pitch rate. Normal flying 6 Dec: 99.9 % below 1.7, highest 3.5. Hits: up to 20
WATCH_R = 6.0              # rad/s yaw rate. Normal flying 6 Dec: highest 2.8 (your yaw stick). Hits: up to 14
WATCH_TILT = 50.0          # deg. Normal flying 6 Dec: highest 22. Hits: 115-150
WATCH_N = 3                # NEW attitude readings in a row over a limit (50 Hz -> 40-60 ms) = IMPACT
WATCH_MIN_M = MIN_HEIGHT_M # m above home (8, the same rule as the buttons): below this the watch only WRITES DOWN
WATCH_COOL_S = 5.0         # s after a recovery / a button hit before the watch acts again
WATCH_MODE_S = 1.5         # s: GUIDED not seen by then -> the script lets go (ArduPilot keeps flying it)
WATCH_SPOT_S = 0.1         # s before the first reading over a limit = "the hit point" (fly-back target, height)
WATCH_KEEP_S = 1.0         # s of readings kept from BEFORE the trigger (saved as phase "before")
WATCH_SAME_S = 1.0         # s after an IMPACT: a new trigger in this time is the SAME impact (listen: 1 line, not 2)


def rel_height(link):
    """Height above home (m) from the FC (GLOBAL_POSITION_INT.relative_alt), None if not received."""
    m = link.msgs.get("GLOBAL_POSITION_INT")
    return None if m is None else m.relative_alt / 1000.0


def flat_dist(a, b):
    """c: horizontal distance (m) between two positions, height ignored."""
    return float(np.linalg.norm(np.asarray(a)[0:2] - np.asarray(b)[0:2]))


def switch_and_limits(link, keeper, guid, limits):
    """c (guard B), at every hit switch ON: read GUID_OPTIONS + the rotation limits FROM THE FC.
    Thrust bit left ON or a limit left at 0 -> put back, wait for the confirmation, read again.
    Returns (ok, text). Not ok = REFUSED, no hit. Same idea as check 10 in throw_real.py."""
    names = ["GUID_OPTIONS"] + list(limits)
    got = link.get_params(names, timeout=2)
    good = lambda g: (len(g) == len(names) and not int(g["GUID_OPTIONS"]) & ic.GUID_THRUST_BIT
                      and all(abs(g[k]) > 1e-6 for k in limits))
    if not good(got) and len(got) == len(names):
        keeper.set({"GUID_OPTIONS": guid, **limits})
        keeper.flush()
        got = link.get_params(names, timeout=2)
        if good(got):
            print(f"[fix] thrust switch / limits were wrong - fixed and read back: {got}")
    if len(got) < len(names):
        return False, "NO ANSWER from the FC"
    return good(got), (f"GUID_OPTIONS {got['GUID_OPTIONS']:.0f}"
                       + "".join(f", {k} {got[k]:.0f}" for k in limits if abs(got[k]) < 1e-6))


def confirm_hit(link, keeper):
    """c (guard A): after the script lets go, wait until the FC confirms the put-back values."""
    names = keeper.pending()
    if keeper.flush():
        if names:
            print("[params] confirmed by the FC: GUID_OPTIONS 0 (thrust switch OFF) + rotation limits")
        return True
    tr.beep(link, tr.TUNE_REFUSED)
    print(f"[params] NOT CONFIRMED by the FC: {', '.join(keeper.pending())} - do NOT hit again. "
          "Switch OFF; the next switch ON checks and fixes it (guard B)")
    return False


def checks(link, keeper, guid, limits, home, repair=True):
    """repair=False (bench --check): read the thrust switch only, never write to the FC."""
    fix, sats = tr.gps(link)
    h = rel_height(link)
    if repair:
        sw_ok, sw_txt = switch_and_limits(link, keeper, guid, limits)  # c (guard B)
    else:
        got = link.get_params(["GUID_OPTIONS"], timeout=2)
        sw_ok = "GUID_OPTIONS" in got and not int(got["GUID_OPTIONS"]) & ic.GUID_THRUST_BIT
        sw_txt = f"GUID_OPTIONS {got.get('GUID_OPTIONS', 'NO ANSWER')} (read only)"
    d = flat_dist(link.pos, home) if link.pos is not None and home is not None else None   # d: bench has no position
    out = [("armed, flying", link.armed and tr.landed_state(link) == 2,
            f"{'armed' if link.armed else 'DISARMED'}, {'in air' if tr.landed_state(link) == 2 else 'ON GROUND'}"),
           ("your mode POSHOLD / LOITER", link.mode in PILOT_MODES, link.mode),
           (f"height >= {MIN_HEIGHT_M:.0f} m above home", h is not None and h >= MIN_HEIGHT_M, f"{h:.1f} m" if h is not None else "no data"),
           ("throttle stick middle", STICK_MID[0] <= tr.rc(link, 3) <= STICK_MID[1], f"CH3 {tr.rc(link, 3)}"),
           ("GPS 3D fix + EKF GPS", fix >= 3 and sats >= tr.MIN_SATS and tr.ekf_gps(link), f"fix {fix}, {sats} sats, EKF {'yes' if tr.ekf_gps(link) else 'NO'}"),
           (f"battery >= {MIN_VOLT} V", tr.volts(link) >= MIN_VOLT, f"{tr.volts(link):.2f} V"),
           ("thrust switch OFF + limits", sw_ok, sw_txt),                      # c (guard B)
           (f"within {FIELD_R_M:.0f} m of the centre", d is not None and d <= FIELD_R_M, f"{d:.1f} m" if d is not None else "no position")]   # c (10 x 10 m field); f: centre = arming spot
    return all(c[1] for c in out), out


_SPOT = None                                                     # e: the current hit point, for north_m / east_m


def log_row(rows, n, kind, phase, t, link, h0, alt0):
    off = (link.pos[0:2] - _SPOT[0:2]) if _SPOT is not None else (0.0, 0.0)   # e: where it is vs the hit point
    rows.append([n, kind, phase, round(t, 3), round(link.tilt_deg, 1), round(float(np.linalg.norm(link.rates)), 2),
                 round(h0 + link.alt - alt0, 2), round(float(np.linalg.norm(link.vel[0:2])), 2), round(float(link.vel[2]), 2)]
                + [round(float(v), 2) for v in link.rates] + [round(float(off[0]), 2), round(float(off[1]), 2)])


class Watch:
    """w1: one check per NEW attitude reading (ATTITUDE_QUATERNION, 50 Hz). IMPACT = WATCH_N readings in a row
    with roll/pitch rate > WATCH_PQ, OR yaw rate > WATCH_R, OR tilt > WATCH_TILT. It never moves the drone itself:
    main() decides what to do with an IMPACT (section W2)."""

    def __init__(self, act):
        self.act = act                                           # "listen" = write down only, "on" = take over
        self.hist = deque(maxlen=int(HZ * 3))                    # the last 3 s of readings
        self.run, self.first, self.last_ms, self.top = 0, None, None, None
        self.same_until = 0.0                                    # WATCH_SAME_S window after an IMPACT
        self.events = []                                         # every IMPACT, acted on or not (_watch.csv)
        self.cool_until = 0.0
        self.hit_seen = None                                     # button hit: first IMPACT already written down?
        self.switch_ok = False                                   # "on": thrust switch OFF + limits confirmed by the FC

    def sample(self, link):
        """Call after link.update(). Returns an IMPACT dict once (at the WATCH_N-th reading in a row), else None."""
        m = link.msgs.get("ATTITUDE_QUATERNION")
        if m is None or link.rates is None or link.q is None or m.time_boot_ms == self.last_ms:
            return None
        self.last_ms = m.time_boot_ms
        now = time.time()
        p, q, r = (float(v) for v in link.rates)
        pq, tilt, h = math.hypot(p, q), float(link.tilt_deg), rel_height(link)
        vel = link.vel if link.vel is not None else np.zeros(3)
        self.hist.append({"t": now, "ms": m.time_boot_ms, "pos": None if link.pos is None else link.pos.copy(),
                          "h": h, "alt": link.alt if link.pos is not None else None,   # bench: no position yet
                          "tilt": tilt, "rate": math.sqrt(p * p + q * q + r * r),
                          "hspd": float(np.linalg.norm(vel[0:2])), "vz": float(vel[2]), "pqr": (p, q, r)})
        why = [w for w, over in (("roll/pitch rate", pq > WATCH_PQ), ("yaw rate", abs(r) > WATCH_R),
                                 ("tilt", tilt > WATCH_TILT)) if over]
        if not why:
            if 0 < self.run < WATCH_N and now >= self.same_until:   # a SHORT spike: 1-2 readings, ArduPilot fixed it
                self.spike(link)
            self.run, self.first = 0, None
            return None
        if self.run == 0:
            self.first = self.hist[-1]
            self.top = {"pq": 0.0, "r": 0.0, "tilt": 0.0, "why": set()}
        self.top = {"pq": max(self.top["pq"], pq), "r": max(self.top["r"], abs(r)), "tilt": max(self.top["tilt"], tilt),
                    "why": self.top["why"] | set(why)}
        self.run += 1
        if self.run != WATCH_N or now < self.same_until:         # still the same impact -> not a new one
            return None
        self.same_until = now + WATCH_SAME_S
        return {"t_first": self.first["t"], "t_trig": now, "ms_first": self.first["ms"], "ms_trig": m.time_boot_ms,
                "why": " + ".join(why), "pq": pq, "r": abs(r), "tilt": tilt, "h": h}

    def spike(self, link):
        """Over a limit for only 1-2 readings (< WATCH_N): written down, NEVER acted on. A sharp knock that
        ArduPilot itself corrects within ~40 ms (SITL 9 Dec: a 17 rad/s ball knock stays under 3 readings)."""
        top = self.top
        e = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "watch": self.act, "context": "short spike",
             "acted": False, "why": " + ".join(sorted(top["why"])), "roll_pitch_rads": round(top["pq"], 2),
             "yaw_rads": round(top["r"], 2), "tilt_deg": round(top["tilt"], 1),
             "height_m": None if self.first["h"] is None else round(self.first["h"], 2), "fc_mode": link.mode,
             "readings": self.run, "why_not": f"only {self.run} reading(s) over a limit (needs {WATCH_N} in a row)"}
        self.events.append(e)
        print(f"[watch] short spike, {self.run} reading(s): roll/pitch {top['pq']:.1f} rad/s, yaw {top['r']:.1f} rad/s, "
              f"tilt {top['tilt']:.0f} deg - not an IMPACT (needs {WATCH_N} in a row), ArduPilot handled it")

    def before(self, t):
        """The last kept reading at or before time t (the hit point), else the oldest one."""
        best = self.hist[0]
        for e in self.hist:
            if e["t"] <= t:
                best = e
        return best

    def note(self, trig, context, acted, link, extra=None):
        e = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "watch": self.act, "context": context,
             "acted": acted, "why": trig["why"], "roll_pitch_rads": round(trig["pq"], 2), "yaw_rads": round(trig["r"], 2),
             "tilt_deg": round(trig["tilt"], 1), "height_m": None if trig["h"] is None else round(trig["h"], 2),
             "fc_mode": link.mode, "detect_ms": round((trig["t_trig"] - trig["t_first"]) * 1000),
             "fc_detect_ms": int(trig["ms_trig"] - trig["ms_first"])}
        e.update(extra or {})
        self.events.append(e)
        return e

    def during_hit(self, link, n, kind, level, t0):
        """Button hit running: the watch only WRITES DOWN when it would have noticed it (once per hit)."""
        trig = self.sample(link)
        if trig is not None and self.hit_seen != n:
            self.hit_seen = n
            e = self.note(trig, f"button hit {n} {kind} {level}", False, link,
                          {"after_hit_start_ms": round((trig["t_trig"] - t0) * 1000)})
            print(f"[watch] would have noticed button hit {n} after {e['after_hit_start_ms']} ms ({trig['why']})")


def one_hit(link, kind, level, mode, n, rows, hover, guid, limits, ff, net, rng, keeper, watch=None):
    """Hit (impact_check.HIT, rotation limits off) -> recovery (PPO + Option B, or attitude-rule) -> GUIDED hold -> back.
    c (16 Nov): every parameter write goes through the keeper and is confirmed (guard A); drift from the hit
    point is measured. e (17 Nov): after the recovery it FLIES BACK to the hit point (position AND height),
    then hands back to you there."""
    pilot_mode, h0, alt0 = link.mode, rel_height(link), link.alt
    global _SPOT
    spot = link.pos.copy()                                       # c: the hit point; drift is measured from here
    _SPOT = spot                                                 # e: step log records north_m / east_m from it
    drift = 0.0
    said = 0.0                                                   # c: largest drift already printed about
    hgt = lambda: h0 + link.alt - alt0                           # height above home, 50 Hz (EKF)
    p, q, r = ic.rates_for(kind, rng)
    goal = ic.BASE_TURNS[kind] * rng.uniform(*ic.CURRICULUM[level])
    planned = goal * 2 * math.pi / float(np.linalg.norm([p, q, r]))
    tr.beep(link, tr.TUNE_READY)
    if not tr.request_mode(link, "GUIDED", timeout=2):
        tr.beep(link, tr.TUNE_REFUSED)
        print(f"REFUSED by ArduPilot: GUIDED not accepted (mode {link.mode})")
        return None
    print(f"HIT {kind} {level} {goal:.1f} turns | rates {p:+.0f} {q:+.0f} {r:+.0f} rad/s | from {h0:.1f} m | {mode}")
    rk = RateKeeper(HZ)
    t0 = t_prev = time.time()
    turned = peak_rate = peak_tilt = 0.0
    low, cut, why, took_over = h0, False, None, False
    if limits:
        keeper.set({k: 0 for k in limits})                        # rotation limits off for the hit (c: confirmed)
    if ff is not None:
        keeper.set({ic.FF_NAME: 0})
    try:
        # ---- the hit
        while turned < goal and time.time() - t0 < ic.CAP * planned:
            ic.send_hit(link, (p, q, r))
            rk.wait()
            link.update()
            keeper.service()                                      # c (guard A)
            drift = max(drift, flat_dist(link.pos, spot))
            now = time.time()
            turned += float(np.linalg.norm(link.rates)) * (now - t_prev) / (2 * math.pi)
            t_prev = now
            peak_rate, peak_tilt, low = max(peak_rate, float(np.linalg.norm(link.rates))), max(peak_tilt, link.tilt_deg), min(low, hgt())
            log_row(rows, n, kind, "hit", now - t0, link, h0, alt0)
            if watch is not None:                                 # w1: listen only - does it notice this hit?
                watch.during_hit(link, n, kind, level, t0)
            if link.mode != "GUIDED" or not link.armed:
                took_over = True
                break
            if hgt() - max(0.0, float(link.vel[2])) ** 2 / (2 * ic.BRAKE) < CUT_HEIGHT_M:
                cut = True
                break
        impact_s = time.time() - t0
        if ff is not None:
            keeper.set({ic.FF_NAME: ff})                          # your value back BEFORE the recovery (c: confirmed)
        # ---- the recovery
        t_rec, b_t, rec_s, rescue, held, phase = time.time(), None, None, False, None, "ppo" if mode == "ppo-policy" else "rule"
        rescued = False                                      # b: True once a rescue happened (the hit = FAILED)
        last = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if not took_over:
            keeper.set({"GUID_OPTIONS": int(guid) | ic.GUID_THRUST_BIT})   # thrust = real thrust (c: confirmed)
        while not took_over and time.time() - t_rec < RECOVER_MAX_S:
            rate, tilt, h, vz = float(np.linalg.norm(link.rates)), link.tilt_deg, hgt(), float(link.vel[2])
            if not rescue and (not rescued or vz > tr.VZ_OK) and h - max(0.0, vz) ** 2 / (2 * ic.RESCUE_BRAKE) < RESCUE_M:
                rescue, rescued, phase = True, True, "rescue"
                print(f"[rescue] would pass {RESCUE_M:.0f} m - attitude-rule, ArduPilot's 400 Hz loop levels it (counts as FAILED)")
            if phase == "ppo" and rate < ic.RATE_OK and tilt < ic.TILT_OK:
                phase, b_t = "hold-brake", time.time() - t_rec       # Option B: level -> height hold brakes
            if rescue:                                            # 13 Dec (as hit_real h): attitude-rule, not the 50 Hz full-thrust rate-rule
                ic.send_attitude(link, *ic.attitude_rule(link, hover))
            elif phase == "ppo":
                qa, thr, last = tr.ppo_step(net, link, hover, alt0, last)
                ic.send_attitude(link, qa, thr)
            elif phase == "rule":
                ic.send_attitude(link, *ic.attitude_rule(link, hover))
            else:
                ic.send_attitude(link, *tr.height_hold(link, hover))
            rk.wait()
            link.update()
            keeper.service()                                      # c (guard A)
            low = min(low, hgt())
            d_now = flat_dist(link.pos, spot)
            if d_now > DRIFT_WARN_M > said:                        # c: printed once
                said = DRIFT_WARN_M
                print(f"[drift] {d_now:.1f} m from the hit point - it flies back once it is level")
            drift = max(drift, d_now)
            peak_rate = max(peak_rate, float(np.linalg.norm(link.rates)))
            log_row(rows, n, kind, phase, time.time() - t0, link, h0, alt0)
            if link.mode != "GUIDED" or not link.armed:
                took_over = True
                break
            if rescue and link.tilt_deg < ic.TILT_OK and float(link.vel[2]) < tr.VZ_OK:
                print("[rescue] fall stopped - ArduPilot GUIDED hold")   # 13 Dec: upright + falling < 1 m/s (the rule does not climb)
                break
            calm = (float(np.linalg.norm(link.rates)) < ic.RATE_OK and link.tilt_deg < ic.TILT_OK
                    and abs(float(link.vel[2])) < tr.VZ_OK)
            held = (held or time.time()) if calm else None
            if held and time.time() - held >= ic.HELD_S:
                rec_s = held - t_rec
                break
        why = "you took over" if took_over else ("rescued" if rescued else ("recovered" if rec_s is not None else f"not calm in {RECOVER_MAX_S:.0f} s"))
    finally:
        keeper.set({"GUID_OPTIONS": int(guid), **(limits or {}), **({ic.FF_NAME: ff} if ff is not None else {})})
        confirm_hit(link, keeper)                                 # c (guard A): the FC must echo them back
    # ---- e (17 Nov): fly back to the EXACT spot it was hit (position and height), then hand back to you there
    ret_s, back_err, returned = 0.0, None, False
    if not took_over and link.armed and link.mode == "GUIDED":
        print(f"[return] flying back to the hit point: {flat_dist(link.pos, spot):.1f} m away, "
              f"height {hgt():.1f} m -> {h0:.1f} m")
        t_r, still = time.time(), None
        while time.time() - t_r < RETURN_MAX_S and link.mode == "GUIDED" and link.armed:
            err = spot - link.pos
            vh = RETURN_GAIN * err[0:2]                            # e-18Nov: cap the SPEED, not each axis
            sh = float(np.linalg.norm(vh))                         #   (17 Nov: 2.8 m/s on a diagonal)
            if sh > RETURN_SPEED:
                vh = vh * (RETURN_SPEED / sh)
            link.send_velocity(float(vh[0]), float(vh[1]), float(np.clip(RETURN_GAIN * err[2], -RETURN_VZ, RETURN_VZ)))
            rk.wait()
            link.update()
            keeper.service()
            low = min(low, hgt())
            drift = max(drift, flat_dist(link.pos, spot))
            log_row(rows, n, kind, "return", time.time() - t0, link, h0, alt0)
            here = (float(np.linalg.norm(spot - link.pos)) < RETURN_OK_M and float(np.linalg.norm(link.vel)) < 0.5)
            #   e-18Nov: no tilt test any more - in wind the drone LEANS to stay put (17 Nov: tilt < 10 deg)
            still = (still or time.time()) if here else None
            if still and time.time() - still >= RETURN_STILL_S:
                returned = True
                break
        ret_s = time.time() - t_r
        back_err = float(np.linalg.norm(spot - link.pos))
        if link.mode == "GUIDED":
            if returned:
                print(f"[return] back at the hit point in {ret_s:.1f} s ({back_err:.1f} m off)")
            else:
                tr.beep(link, tr.TUNE_REFUSED)
                print(f"[return] NOT back after {RETURN_MAX_S:.0f} s ({back_err:.1f} m off) - handing it to you anyway")
            ok_back = tr.request_mode(link, pilot_mode, timeout=2)
            if not ok_back:
                ok_land = tr.request_mode(link, "LAND", timeout=2)
                print(f"[return] {pilot_mode} refused - " + ("LAND" if ok_land else "LAND REFUSED: TAKE OVER with CH8"))
            print(f"[return] back to you in {link.mode}")
        else:
            why = "you took over (fly-back)"                       # e-18Nov: was saved as 'recovered'
            print(f"[return] you took over ({link.mode}) - the script lets go")
    elif took_over:
        print(f"[stop] you took over ({link.mode}) - the script lets go")
    tr.beep(link, tr.TUNE_REFUSED)
    return {"n": n, "type": kind, "level": level, "mode": mode, "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "planned_turns": round(goal, 2), "turns": round(turned, 2), "impact_s": round(impact_s, 2), "hit_cut": cut,
            "peak_rate_rads": round(peak_rate, 2), "peak_tilt_deg": round(peak_tilt, 1), "height_before_m": round(h0, 2),
            "lowest_m": round(low, 2), "height_lost_m": round(h0 - low, 2), "b_handover_s": round(b_t, 2) if b_t is not None else None,
            "recovered": rec_s is not None and not rescued, "recovered_s": round(rec_s, 2) if rec_s is not None else None,
            "rescued": rescued, "ended": why, "back_mode": link.mode,
            "drift_m": round(drift, 2),                            # c: furthest it got from the hit point
            "returned": returned, "return_s": round(ret_s, 1),     # e: flew back to the hit point?
            "back_err_m": round(back_err, 2) if back_err is not None else None,
            "volt": round(tr.volts(link), 2)}


def watch_recover(link, trig, watch, mode, n, rows, hover, guid, limits, net, keeper):
    """w1: an IMPACT nobody announced -> GUIDED -> recovery (PPO + Option B, the SAME loop as one_hit) -> fly back
    to where it was hit -> your mode. The time starts at the FIRST reading over a limit (t = 0 in _steps.csv)."""
    global _SPOT
    pilot_mode = link.mode
    pre = watch.before(trig["t_first"] - WATCH_SPOT_S)           # the hit point: just BEFORE the hit moved it
    spot = (pre["pos"] if pre["pos"] is not None else link.pos).copy()
    h0 = pre["h"] if pre["h"] is not None else rel_height(link)
    alt0 = pre["alt"] if pre["alt"] is not None else link.alt
    _SPOT = spot
    t0 = trig["t_first"]
    hgt = lambda: h0 + link.alt - alt0
    kind = "watch"
    for e in watch.hist:                                          # the readings BEFORE the trigger (phase "before")
        if e["t"] >= t0 - WATCH_KEEP_S and e["pos"] is not None and e["alt"] is not None:
            rows.append([n, kind, "before", round(e["t"] - t0, 3), round(e["tilt"], 1), round(e["rate"], 2),
                         round(h0 + e["alt"] - alt0, 2), round(e["hspd"], 2), round(e["vz"], 2)]
                        + [round(v, 2) for v in e["pqr"]] + [round(float(e["pos"][0] - spot[0]), 2), round(float(e["pos"][1] - spot[1]), 2)])
    low = min([h0] + [h0 + e["alt"] - alt0 for e in watch.hist if e["t"] >= t0 and e["alt"] is not None])
    peak_rate = max([e["rate"] for e in watch.hist if e["t"] >= t0] + [0.0])
    peak_tilt = max([e["tilt"] for e in watch.hist if e["t"] >= t0] + [0.0])
    drift, said = 0.0, 0.0
    print(f"IMPACT ({trig['why']}) | roll/pitch {trig['pq']:.1f} rad/s, yaw {trig['r']:.1f} rad/s, tilt {trig['tilt']:.0f} deg "
          f"| noticed {1000 * (trig['t_trig'] - t0):.0f} ms after the first reading | from {h0:.1f} m | {mode} -> GUIDED")
    rk = RateKeeper(HZ)
    t_rec = trig["t_trig"]
    with link.io_lock:
        link.m.set_mode("GUIDED")                                # no waiting: commands go out from the first step
    t_set, t_guided, t_cmd = time.time(), None, None
    if limits:
        keeper.set({k: 0 for k in limits})                       # as during a button hit + its recovery (one_hit)
    keeper.set({"GUID_OPTIONS": int(guid) | ic.GUID_THRUST_BIT})  # thrust = real thrust, as in one_hit's recovery
    b_t, rec_s, rescue, rescued, held, took_over = None, None, False, False, None, False
    phase = "ppo" if mode == "ppo-policy" else "rule"
    last = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    why = None
    try:
        while time.time() - t_rec < RECOVER_MAX_S:
            if t_guided is None:
                if link.mode == "GUIDED":
                    t_guided = time.time()
                elif time.time() - t_rec > WATCH_MODE_S:
                    why = "GUIDED not accepted"
                    print(f"[watch] GUIDED not accepted in {WATCH_MODE_S} s (mode {link.mode}) - the script lets go")
                    break
                elif time.time() - t_set > 0.1:
                    with link.io_lock:
                        link.m.set_mode("GUIDED")
                    t_set = time.time()
            rate, tilt, h, vz = float(np.linalg.norm(link.rates)), link.tilt_deg, hgt(), float(link.vel[2])
            if not rescue and (not rescued or vz > tr.VZ_OK) and h - max(0.0, vz) ** 2 / (2 * ic.RESCUE_BRAKE) < RESCUE_M:
                rescue, rescued, phase = True, True, "rescue"
                print(f"[rescue] would pass {RESCUE_M:.0f} m - attitude-rule, ArduPilot's 400 Hz loop levels it (counts as FAILED)")
            if phase == "ppo" and rate < ic.RATE_OK and tilt < ic.TILT_OK:
                phase, b_t = "hold-brake", time.time() - t_rec       # Option B: level -> height hold brakes
            if rescue:                                            # 13 Dec (as hit_real h): attitude-rule, not the 50 Hz full-thrust rate-rule
                ic.send_attitude(link, *ic.attitude_rule(link, hover))
            elif phase == "ppo":
                qa, thr, last = tr.ppo_step(net, link, hover, alt0, last)
                ic.send_attitude(link, qa, thr)
            elif phase == "rule":
                ic.send_attitude(link, *ic.attitude_rule(link, hover))
            else:
                ic.send_attitude(link, *tr.height_hold(link, hover))
            if t_cmd is None:
                t_cmd = time.time()
            rk.wait()
            link.update()
            keeper.service()
            low = min(low, hgt())
            d_now = flat_dist(link.pos, spot)
            if d_now > DRIFT_WARN_M > said:
                said = DRIFT_WARN_M
                print(f"[drift] {d_now:.1f} m from the hit point - it flies back once it is level")
            drift = max(drift, d_now)
            peak_rate = max(peak_rate, float(np.linalg.norm(link.rates)))
            peak_tilt = max(peak_tilt, link.tilt_deg)
            log_row(rows, n, kind, phase, time.time() - t0, link, h0, alt0)
            if (t_guided is not None and link.mode != "GUIDED") or not link.armed:
                took_over = True
                break
            if rescue and t_guided is not None and link.tilt_deg < ic.TILT_OK and float(link.vel[2]) < tr.VZ_OK:
                print("[rescue] fall stopped - ArduPilot GUIDED hold")   # 13 Dec: as hit_real h, once GUIDED is accepted
                break
            calm = (float(np.linalg.norm(link.rates)) < ic.RATE_OK and link.tilt_deg < ic.TILT_OK
                    and abs(float(link.vel[2])) < tr.VZ_OK)
            held = (held or time.time()) if calm else None
            if held and time.time() - held >= ic.HELD_S:
                rec_s = held - t_rec
                break
        if why is None:
            why = "you took over" if took_over else ("rescued" if rescued else ("recovered" if rec_s is not None else f"not calm in {RECOVER_MAX_S:.0f} s"))
    finally:
        keeper.set({"GUID_OPTIONS": int(guid), **(limits or {})})
        confirm_hit(link, keeper)
    ret_s, back_err, returned = 0.0, None, False
    if not took_over and link.armed and link.mode == "GUIDED":
        print(f"[return] flying back to the hit point: {flat_dist(link.pos, spot):.1f} m away, "
              f"height {hgt():.1f} m -> {h0:.1f} m")
        t_r, still = time.time(), None
        while time.time() - t_r < RETURN_MAX_S and link.mode == "GUIDED" and link.armed:
            err = spot - link.pos
            vh = RETURN_GAIN * err[0:2]
            sh = float(np.linalg.norm(vh))
            if sh > RETURN_SPEED:
                vh = vh * (RETURN_SPEED / sh)
            link.send_velocity(float(vh[0]), float(vh[1]), float(np.clip(RETURN_GAIN * err[2], -RETURN_VZ, RETURN_VZ)))
            rk.wait()
            link.update()
            keeper.service()
            low = min(low, hgt())
            drift = max(drift, flat_dist(link.pos, spot))
            log_row(rows, n, kind, "return", time.time() - t0, link, h0, alt0)
            here = (float(np.linalg.norm(spot - link.pos)) < RETURN_OK_M and float(np.linalg.norm(link.vel)) < 0.5)
            still = (still or time.time()) if here else None
            if still and time.time() - still >= RETURN_STILL_S:
                returned = True
                break
        ret_s = time.time() - t_r
        back_err = float(np.linalg.norm(spot - link.pos))
        if link.mode == "GUIDED":
            if returned:
                print(f"[return] back at the hit point in {ret_s:.1f} s ({back_err:.1f} m off)")
            else:
                tr.beep(link, tr.TUNE_REFUSED)
                print(f"[return] NOT back after {RETURN_MAX_S:.0f} s ({back_err:.1f} m off) - handing it to you anyway")
            ok_back = tr.request_mode(link, pilot_mode, timeout=2)
            if not ok_back:
                ok_land = tr.request_mode(link, "LAND", timeout=2)
                print(f"[return] {pilot_mode} refused - " + ("LAND" if ok_land else "LAND REFUSED: TAKE OVER with CH8"))
            print(f"[return] back to you in {link.mode}")
        else:
            why = "you took over (fly-back)"
            print(f"[return] you took over ({link.mode}) - the script lets go")
    elif took_over:
        print(f"[stop] you took over ({link.mode}) - the script lets go")
    tr.beep(link, tr.TUNE_REFUSED)
    ms = lambda t: round((t - trig["t_trig"]) * 1000) if t is not None else None
    return {"n": n, "type": kind, "level": None, "mode": mode, "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "trigger": trig["why"], "detect_ms": round((trig["t_trig"] - t0) * 1000),
            "fc_detect_ms": int(trig["ms_trig"] - trig["ms_first"]),
            "guided_ms": ms(t_guided), "first_cmd_ms": ms(t_cmd),
            "trig_roll_pitch_rads": round(trig["pq"], 2), "trig_yaw_rads": round(trig["r"], 2), "trig_tilt_deg": round(trig["tilt"], 1),
            "peak_rate_rads": round(peak_rate, 2), "peak_tilt_deg": round(peak_tilt, 1), "height_before_m": round(h0, 2),
            "lowest_m": round(low, 2), "height_lost_m": round(h0 - low, 2), "b_handover_s": round(b_t, 2) if b_t is not None else None,
            "recovered": rec_s is not None and not rescued, "recovered_s": round(rec_s, 2) if rec_s is not None else None,
            "rescued": rescued, "ended": why, "back_mode": link.mode, "drift_m": round(drift, 2),
            "returned": returned, "return_s": round(ret_s, 1),
            "back_err_m": round(back_err, 2) if back_err is not None else None, "volt": round(tr.volts(link), 2)}


def check(link):
    """Bench: never arms, never changes a mode or parameter. Switches, buzzer, the checks, link rates."""
    print("CHECK - never arms, never moves, never writes to the FC. Press each LEFT button (CH11/12/13) and each "
          "RIGHT button (CH14/15/16). Ctrl+C to stop.")
    imu, att = tr.Rate(), tr.Rate()
    w = Watch("listen")                                          # w1: tilt / twist the drone BY HAND to test it
    link.update()
    home = link.pos.copy() if link.pos is not None else None
    was = {ch: tr.rc(link, ch) for ch in list(HIT_CH) + list(LEVEL_CH)}
    t_print = 0.0
    while True:
        link.update()
        imu.feed(link.msgs.get("RAW_IMU"))
        att.feed(link.msgs.get("ATTITUDE_QUATERNION"))
        trig = w.sample(link)
        if trig is not None:
            print(f"[watch] WOULD NOTICE an impact: {trig['why']} | roll/pitch {trig['pq']:.1f} rad/s, yaw {trig['r']:.1f} "
                  f"rad/s, tilt {trig['tilt']:.0f} deg | {1000 * (trig['t_trig'] - trig['t_first']):.0f} ms")
        for ch, kind in HIT_CH.items():
            v = tr.rc(link, ch)
            if v > tr.CH_HIGH >= was[ch]:
                ok, out = checks(link, None, 0, {}, home, repair=False)
                print(f"switch CH{ch} ON -> {kind} hit | buzzer: 3 short = 'hit starts', then 2 long = 'refused / ended'")
                tr.beep(link, tr.TUNE_READY)
                time.sleep(1.5)
                tr.beep(link, tr.TUNE_REFUSED)
                print("checks: " + ("ALL PASS" if ok else "would REFUSE") + " (on the bench 'flying' and 'height' are NO: right)")
                for nm, good, txt in out:
                    print(f"   {'ok ' if good else 'NO '} {nm:<30} {txt}")
            was[ch] = v
        for ch, lv in LEVEL_CH.items():
            v = tr.rc(link, ch)
            if v > tr.CH_HIGH >= was[ch]:
                print(f"button CH{ch} -> level {lv} | buzzer: {list(LEVEL_CH.values()).index(lv) + 1} high beep(s)")
                tr.beep(link, TUNE_LEVEL[lv])
            was[ch] = v
        if time.time() - t_print > 1.0:
            h = rel_height(link)
            print(f"CH11 {tr.rc(link, 11)} CH12 {tr.rc(link, 12)} CH13 {tr.rc(link, 13)} | "
                  f"CH14 {tr.rc(link, 14)} CH15 {tr.rc(link, 15)} CH16 {tr.rc(link, 16)} | CH3 {tr.rc(link, 3)} | "
                  f"IMU {imu.hz:.0f} Hz ATT {att.hz:.0f} Hz | height {('%.1f m' % h) if h is not None else '-'} | "
                  f"{tr.volts(link):.2f} V | {link.mode}")
            if link.rates is not None and link.q is not None:
                p_, q_, r_ = (float(v) for v in link.rates)
                print(f"   watch: roll/pitch {math.hypot(p_, q_):.1f} rad/s (limit {WATCH_PQ}) | yaw {abs(r_):.1f} rad/s "
                      f"(limit {WATCH_R}) | tilt {link.tilt_deg:.0f} deg (limit {WATCH_TILT:.0f})")
            t_print = time.time()
        time.sleep(0.01)


def save(base, results, rows, meta, events=None):
    with open(f"{base}.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for e in results for k in e)) or ["n"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    with open(f"{base}_steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "type", "phase", "t_s", "tilt_deg", "rate_rads", "height_m", "hspeed_ms", "vdown_ms",
                    "p_rads", "q_rads", "r_rads", "north_m", "east_m"])
        w.writerows(rows)
    with open(f"{base}_watch.csv", "w", newline="") as f:          # w1: every IMPACT the watch noticed
        keys = list(dict.fromkeys(k for e in (events or []) for k in e)) or ["date"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(events or [])
    with open(f"{base}.json", "w") as f:
        json.dump(dict(meta, results=results, watch_events=events or []), f, indent=2)
    for ext in (".csv", "_steps.csv", "_watch.csv", ".json"):
        fd = os.open(f"{base}{ext}", os.O_RDWR)       # RDWR: Windows (SITL on the PC) cannot fsync a read-only file
        os.fsync(fd)
        os.close(fd)


def main(args):
    if args.mode is None:
        txt = Path(tr.MODE_FILE).read_text().strip() if Path(tr.MODE_FILE).exists() else ""
        args.mode = txt if txt in ("attitude-rule", "ppo-policy") else "ppo-policy"
    if args.watch is None:                                       # w1: like mode.txt - the autostart reads watch.txt
        txt = Path(WATCH_FILE).read_text().strip() if Path(WATCH_FILE).exists() else ""
        args.watch = txt if txt in ("listen", "on") else "listen"
    signal.signal(signal.SIGTERM, tr.on_sigterm)
    net = None
    if args.mode == "ppo-policy" and not args.check:
        if not Path(tr.ACTOR).exists():
            raise SystemExit(f"No {tr.ACTOR}: run on the PC  py .\\export_ppo_onnx.py  and copy the .onnx to the Pi")
        net = tr.OnnxActor(tr.ACTOR)
        print(f"PPO (ONNX) loaded: {net.source}")
    link = tr.RealLink(args.conn, baud=args.baud, rate_hz=50)
    if args.check:
        t_end = time.time() + 10
        while time.time() < t_end and link.q is None:
            link.update()
            time.sleep(0.05)
    else:
        for _ in range(8):
            try:
                link.wait_state(timeout=15)
                break
            except RuntimeError:
                print("waiting for the EKF position (GPS fix) ...")
        else:
            raise SystemExit("No position from the EKF after 2 min - check GPS")
    for msg_id, hz in ((M.MAVLINK_MSG_ID_RAW_IMU, 50), (M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 10),
                       (M.MAVLINK_MSG_ID_RC_CHANNELS, 20), (M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10),
                       (M.MAVLINK_MSG_ID_SYS_STATUS, 2), (M.MAVLINK_MSG_ID_GPS_RAW_INT, 2),
                       (M.MAVLINK_MSG_ID_EKF_STATUS_REPORT, 2)):
        link.request_rate(msg_id, hz)
    need = {"RAW_IMU", "EXTENDED_SYS_STATE", "RC_CHANNELS", "GLOBAL_POSITION_INT"} | set(tr.DATA_MSGS)
    t_end, t_ask = time.time() + 20, time.time()
    while time.time() < t_end and not need <= set(link.msgs):
        link.update()
        if time.time() - t_ask > 2.0:
            tr.ask_data_again(link)
            link.request_rate(M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10)
            t_ask = time.time()
        time.sleep(0.05)
    if need - set(link.msgs):
        raise SystemExit(f"The FC does not send {', '.join(sorted(need - set(link.msgs)))} - check SERIAL2 (2 / 921)")
    if args.check:
        try:
            check(link)
        except KeyboardInterrupt:
            print("\ncheck stopped")
        return
    p = link.get_params(["GUID_OPTIONS", "MOT_THST_HOVER", ic.FF_NAME])
    hover = float(p.get("MOT_THST_HOVER", 0.149))
    guid, limits = tr.restore_left_values(link, int(p.get("GUID_OPTIONS", 0)), ic.read_limits(link))
    ff = p.get(ic.FF_NAME)
    if ff is not None and int(ff) == 0:
        raise SystemExit(f"STOP - {ic.FF_NAME} is 0 (left from a stopped run?) - set it back to 1 in Mission Planner")
    if not (ic.HIT == "lead" and ic.LEAD_FF_OFF):                # g (10 Dec): FF 0 during the hit is for the LEAD hit
        ff = None                                                #   only. Rate hit + FF 0: the spin never finished
    if not limits:
        raise SystemExit("Could not read the ATC_ACCEL limits - not hitting without them")
    keeper = tr.ParamKeeper(link)                                # c (guard A)
    link.update()
    home = link.pos.copy()                                       # c: the middle of your field = where you start me ...
    was_armed = link.armed                                       # f (5 Dec): ... until you ARM - then where you armed
    rng = np.random.RandomState(int(time.time()))
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / f"watch_real_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    watch = Watch(args.watch)                                    # w1
    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "mode": args.mode, "level": args.level,
            "hover": hover, "model": net.source if net else None, "version": "w1 + rescue h (13 Dec 2026)", "base": "hit_real h (13 Dec 2026)", "hit": ic.HIT,
            "watch": args.watch, "watch_pq_rads": WATCH_PQ, "watch_r_rads": WATCH_R, "watch_tilt_deg": WATCH_TILT,
            "watch_n": WATCH_N, "watch_min_m": WATCH_MIN_M, "watch_cool_s": WATCH_COOL_S,
            "option_b": True, "centre": "where you arm (f)",
            "min_height_m": MIN_HEIGHT_M, "cut_height_m": CUT_HEIGHT_M, "rescue_m": RESCUE_M,
            "field_r_m": FIELD_R_M, "return_max_s": RETURN_MAX_S, "return_ok_m": RETURN_OK_M,
            "hit_ch": HIT_CH, "level_ch": LEVEL_CH, "limits": limits, "guid_options": guid, "rate_ff": p.get(ic.FF_NAME),
            "ff_off_during_hit": ff is not None}
    results, rows, n = [], [], 0
    level = args.level                                           # d: the right buttons change it
    was = {ch: tr.rc(link, ch) for ch in list(HIT_CH) + list(LEVEL_CH)}
    t_print = 0.0
    print(f"Connected | {args.mode} + Option B | level {level} (right buttons: CH14 easy / CH15 medium / CH16 hard) "
          f"| hover thrust {hover:.3f} | limits {limits}")
    print(f"WATCH {args.watch.upper()} | impact = {WATCH_N} readings in a row with roll/pitch > {WATCH_PQ} rad/s OR yaw > "
          f"{WATCH_R} rad/s OR tilt > {WATCH_TILT:.0f} deg | "
          + ("it TAKES OVER (PosHold/Loiter, armed, flying, >= %.0f m, throttle middle)" % WATCH_MIN_M if args.watch == "on"
             else "LISTEN: it only writes down, it NEVER takes over") + f" | hit method {ic.HIT}")
    tr.beep(link, tr.TUNE_START[args.mode])
    time.sleep(1.6)                                              # e-18Nov autostart: let the start tune finish, then
    tr.beep(link, TUNE_LEVEL[level])                             #   1/2/3 HIGH beeps = this is hit_real (not throw_real)
    print(f"[start] start tune + {list(LEVEL_CH.values()).index(level) + 1} high beep(s) = hit_real ready, level {level}")
    print(f"Pi READY - ARM on your marker: where you arm is the centre of the field (a hit further than "
          f"{FIELD_R_M:.0f} m from it is refused).")
    print("Take off yourself, climb to 10 m, CH8 POSHOLD, sticks middle. RIGHT button = level (1/2/3 high beeps), "
          "then LEFT button = hit (CH11 flip / CH12 bird / CH13 spin). Ctrl+C to end.")
    try:
        while True:
            link.update()
            if link.armed and not was_armed and link.pos is not None:   # f (5 Dec): centre = where you ARM
                home = link.pos.copy()
                print(f"[centre] armed here - this spot is now the centre of the {FIELD_R_M:.0f} m circle")
                if args.watch == "on":                           # w1: guard B once at arming (the watch cannot wait 2 s)
                    sw_ok, sw_txt = switch_and_limits(link, keeper, guid, limits)
                    print(f"[watch] thrust switch + limits at arming: {'OK' if sw_ok else 'NOT OK - the watch will only write down'} ({sw_txt})")
                    watch.switch_ok = sw_ok
            was_armed = link.armed
            trig = watch.sample(link)                            # w1: THE WATCH (section W2)
            if trig is not None:
                h = rel_height(link)
                why_not = [txt for txt, bad in (
                    ("listen only", args.watch != "on"),
                    ("cool-down after a recovery / hit", time.time() < watch.cool_until),
                    ("not armed / not in the air", not link.armed or tr.landed_state(link) != 2),
                    (f"mode {link.mode} (needs POSHOLD / LOITER)", link.mode not in PILOT_MODES),
                    (f"height {h:.1f} m < {WATCH_MIN_M:.0f} m" if h is not None else "no height", h is None or h < WATCH_MIN_M),
                    (f"throttle stick not middle (CH3 {tr.rc(link, 3)})", not STICK_MID[0] <= tr.rc(link, 3) <= STICK_MID[1]),
                    ("thrust switch / limits not confirmed by the FC", args.watch == "on" and not watch.switch_ok)) if bad]
                if why_not:
                    watch.note(trig, "flying", False, link, {"why_not": "; ".join(why_not)})
                    print(f"[watch] IMPACT noticed ({trig['why']}: roll/pitch {trig['pq']:.1f}, yaw {trig['r']:.1f} rad/s, "
                          f"tilt {trig['tilt']:.0f} deg) - NOT acting: {'; '.join(why_not)}")
                    save(base, results, rows, meta, watch.events)
                else:
                    watch.note(trig, "flying", True, link)
                    e = watch_recover(link, trig, watch, args.mode, n + 1, rows, hover, guid, limits, net, keeper)
                    n += 1
                    results.append(e)
                    save(base, results, rows, meta, watch.events)
                    print(f"Watch {n} | IMPACT {e['trigger']} | noticed {e['detect_ms']} ms | GUIDED {e['guided_ms']} ms | "
                          f"height lost {e['height_lost_m']} m (lowest {e['lowest_m']} m) | B hand-over {e['b_handover_s']} s | "
                          f"{'RECOVERED ' + str(e['recovered_s']) + ' s' if e['recovered'] else 'NOT recovered'}"
                          f"{' | RESCUED' if e['rescued'] else ''} | drift {e['drift_m']} m"
                          f" | back {'YES ' + str(e['return_s']) + ' s' if e['returned'] else 'NO'} | {e['ended']} | now {e['back_mode']}")
                    watch.cool_until = time.time() + WATCH_COOL_S
                    watch.run = 0
                    watch.switch_ok = not keeper.pending()       # the FC echoed every value back (guard A)
            for ch, lv in LEVEL_CH.items():                      # d: right buttons set the level
                v = tr.rc(link, ch)
                if v > tr.CH_HIGH >= was[ch]:
                    level = lv
                    tr.beep(link, TUNE_LEVEL[lv])
                    print(f"[level] {lv} (CH{ch}) - {list(LEVEL_CH.values()).index(lv) + 1} high beep(s)")
                was[ch] = v
            for ch, kind in HIT_CH.items():
                v = tr.rc(link, ch)
                if v > tr.CH_HIGH >= was[ch]:
                    ok, out = checks(link, keeper, guid, limits, home)
                    if not ok:
                        tr.beep(link, tr.TUNE_REFUSED)
                        print("REFUSED: " + "; ".join(f"{nm} ({txt})" for nm, good, txt in out if not good))
                    else:
                        e = one_hit(link, kind, level, args.mode, n + 1, rows, hover, guid, limits, ff, net, rng, keeper, watch)
                        watch.cool_until = time.time() + WATCH_COOL_S     # w1: no watch action right after a button hit
                        watch.run = 0
                        watch.switch_ok = args.watch == "on" and not keeper.pending()
                        if e is not None:
                            n += 1
                            results.append(e)
                            save(base, results, rows, meta, watch.events)
                            print(f"Hit {n} | {kind} {level} | {args.mode} | turns {e['turns']}/{e['planned_turns']} in "
                                  f"{e['impact_s']} s | peak rate {e['peak_rate_rads']} | height lost {e['height_lost_m']} m "
                                  f"(lowest {e['lowest_m']} m) | B hand-over {e['b_handover_s']} s | "
                                  f"{'RECOVERED ' + str(e['recovered_s']) + ' s' if e['recovered'] else 'NOT recovered'}"
                                  f"{' | RESCUED' if e['rescued'] else ''} | drift {e['drift_m']} m"
                                  f" | back {'YES ' + str(e['return_s']) + ' s' if e['returned'] else 'NO'} | {e['ended']} | now {e['back_mode']}")
                            print(f"Next hit: switch OFF, check height, then a right button for the level (now {level}) and a left button.")
                    v = tr.rc(link, ch)
                    for lc in LEVEL_CH:                          # d: a right button pressed DURING the hit is ignored
                        was[lc] = tr.rc(link, lc)
                was[ch] = v
            if time.time() - t_print > 2.0:
                tr.ask_data_again(link)
                h = rel_height(link)
                fix, sats = tr.gps(link)
                dc = flat_dist(link.pos, home) if link.pos is not None and home is not None else None   # f
                print(f"WAIT | watch {args.watch} ({len(watch.events)} noticed) | level {level} | height {('%.1f m' % h) if h is not None else '-'} | "
                      f"centre {('%.1f m' % dc) if dc is not None else '-'} | {link.mode} {'ARMED' if link.armed else 'disarmed'} | "
                      f"CH3 {tr.rc(link, 3)} | CH11 {tr.rc(link, 11)} CH12 {tr.rc(link, 12)} CH13 {tr.rc(link, 13)} | "
                      f"GPS {fix} {sats} sats | {tr.volts(link):.2f} V")
                t_print = time.time()
            time.sleep(0.01)                                     # w1: 0.02 -> 0.01 so the watch sees every 50 Hz reading
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        try:
            keeper.set({"GUID_OPTIONS": guid, **limits, **({ic.FF_NAME: ff} if ff is not None else {})})
            confirm_hit(link, keeper)                             # c (guard A): never leave the FC wrong on exit
        except Exception as e:                                    # e: link gone on exit -> still save the logs
            print(f"[exit] could not confirm settings ({e}) - check GUID_OPTIONS in Mission Planner before the next flight")
        save(base, results, rows, meta, watch.events)
        print(f"Saved: {base}.csv / _steps.csv / _watch.csv / .json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=None, choices=["attitude-rule", "ppo-policy"],
                    help="default: the word in mode.txt, else ppo-policy (with Option B)")
    ap.add_argument("--level", default="easy", choices=["easy", "medium", "hard"], help="STARTING hit size - the right buttons (CH14/15/16) change it in flight")
    ap.add_argument("--check", action="store_true", help="bench: switches, buzzer, checks, the watch by hand - never arms, never moves")
    ap.add_argument("--watch", default=None, choices=["listen", "on"],
                    help="w1: listen = only write down every impact (safe); on = take over and recover. "
                         "Leave out = the word in watch.txt, else listen")
    ap.add_argument("--conn", default="/dev/serial0", help="Pi UART (SITL test: tcp:127.0.0.1:5762)")
    ap.add_argument("--baud", type=int, default=921600)
    try:
        main(ap.parse_args())
    except KeyboardInterrupt:
        print("stopped (before the WAIT loop - no hits, nothing to save)")
