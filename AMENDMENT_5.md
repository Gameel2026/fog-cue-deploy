# Amendment 5: preliminary on-body technical test

Committed before the walking run described here. The test was not part of the original plan. The model, thresholds, features, application and the results already reported are unchanged.

## Purpose and scope

All live runs so far were made with the device on a desk. This amendment adds a preliminary on-body technical test. It examines whether the decisions made on the device during walking match an offline replay of the same samples, and whether sampling and timing remain adequate when the device is worn.

- One healthy adult wears the device. The wearer is one of the authors and knows the protocol.
- No patient is involved, and no cue is delivered to the wearer. Cue decisions are only logged.
- A healthy person has no freezing of gait, so detection performance is not assessed.
- The results describe one wearer, one device and one session. They are not generalised to other wearers.

## Device and placement

Device B (Pixel 7, Android 17, stock build) runs the Amendment 3 version of the application with the frozen model (hash `5b53630c…`) and the home thresholds. It is worn in a belt at the centre of the lower back, in portrait position, with the charging port down and the screen facing away from the body. The screen is off during the run and the charger is unplugged.

The screen direction follows from the application mapping (V = −y/g, ML = x/g, AP = −z/g). With the screen facing away from the body, AP points forwards, as in DeFOG, whose thresholds are used on the device. No statement of the AP direction was found for DeFOG or tDCS-FoG in the dataset files and the contest paper that were checked, so the AP direction was estimated from the signals (`fd_axes.py`, `fd_axes_sts.py`). In the same check, AP in tDCS-FoG pointed the opposite way to AP in DeFOG. The ML direction could not be determined.

## Protocol (22 min)

Minute 0 is the start of the live run in the application.

| Minutes | Activity |
|---|---|
| 0–2 | fitting the device and quiet standing |
| 2–8 | walking |
| 8–11 | walking with ordinary turns |
| 11–14 | walking with stops |
| 14–17 | sit-to-stand |
| 17–20 | walking |
| 20–22 | quiet standing |

The application plays fixed motion prompts at minutes 5, 6, 15 and 16. They were built for the desk runs, do not depend on the cue decisions, and are ignored by the wearer.

## Setup check (3 min)

A separate 3-min live run is made first: fitting and quiet standing (0–1), walking (1–2), and three slow forward bows (2–3). `fd_walk.py --setup` reads only the raw samples and the event log. It does not read the decisions, and cue activations are not looked at. The setup is accepted when:

- the device is upright in quiet standing (V at or below −0.90, |ML| at most 0.17);
- AP falls by at least 0.2 in a forward bow, which confirms that the screen faces away from the body;
- the input rate is at least 100 Hz and no sampling gap exceeds 100 ms.

If a condition is not met, the belt or device is adjusted and the check is repeated. All setup runs are kept and listed.

## Outcomes

Primary outcomes, computed with `fd_live.py` as in L1:

- decision agreement with the offline replay of the logged samples;
- maximum |Δp|;
- share of decisions within 100 ms of the last sample of their window;
- sampling gaps.

The first three are read against the L1 criteria (100%, 1e-5 and at least 99%). Sampling gaps are reported without a criterion.

Descriptive outcomes, reported whatever their value:

- number of cue activations, in total, per hour and per activity;
- percentage of time with the cue on;
- trunk orientation relative to the training frame, given as the angle from the median DeFOG walking orientation.

Cue activations in walking are placed next to those of the DeFOG patients without any FoG episode. This comparison is descriptive.

## Repeating the run

The run may be repeated only for these technical reasons:

- the application stopped early, or the output files are missing or incomplete;
- the run length or the model file was wrong;
- the device came loose, or its orientation changed by more than 20° between the first and last quiet standing;
- the wearer had to stop.

`fd_walk.py --check` tests the recorded conditions from the raw samples and the event log. Whether to repeat is decided before the decisions are read. The number of cue activations, the cue-on time, the decision agreement and the delays are not reasons to repeat a run. All runs are kept and reported, including repeated ones.

Changes to this protocol, if needed, are documented in a further amendment.
