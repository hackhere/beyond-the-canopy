# Beyond the Canopy

**Ooty Hacks 2026 · Mission 02**

Multimodal biodiversity discovery and unknown species recognition

[Explore the dashboard](https://beyond-the-canopy-alpha.vercel.app/) · [Try a recording or photo](https://beyond-the-canopy-alpha.vercel.app/analyse) · [View the review queue](https://beyond-the-canopy-alpha.vercel.app/queue)

## The problem

A forest recorder picks up a faint call through heavy rain. A nearby camera captures a familiar bird. Two mornings later, the call returns without a photograph. **Was the bird in the frame really the caller?**

Many monitoring systems can only choose from a fixed list of species. When calls overlap or an unfamiliar animal appears, a confident but incorrect label can hide a discovery.

Beyond the Canopy brings together wildlife recordings, camera-trap images and ecological data to help teams decide **what deserves a second look and why**.

## Who it helps

| Who | How they can use it |
| --- | --- |
| Wildlife researchers and bioacousticians | Find recurring unfamiliar calls, listen to the original clips and compare their spectrograms. |
| Ecologists and conservation teams | Check whether a sighting fits the habitat, time of day and local records, then explore unusual patterns across surveys. |
| Forest officers and field survey teams | Use the strongest leads to decide where to return, when to listen and what evidence to collect next. |

## How it works

1. **Prepare the evidence.** Check for duplicates, missing records and inconsistent labels. Sound or imagery alone can still be useful.
2. **Recognise wildlife.** Look for overlapping calls amid background noise, locate multiple animals in a frame and flag blurred or poorly lit photos.
3. **Check the context.** Combine sound and photos only when they come from the same event. Show where predictions disagree and whether they fit the habitat, weather and time of day.
4. **Find recurring patterns.** Learn similarities from unlabelled examples and group unfamiliar calls or images that recur across observations.

The dashboard shows four possible outcomes alongside confidence scores, supporting evidence and reasons for review.

| Outcome | What it tells the reviewer |
| --- | --- |
| **Known species** | The evidence closely matches a species the model recognises. |
| **Potentially unfamiliar** | The signal appears biological but differs from familiar examples. |
| **Noise or false detection** | Rain, wind or an empty camera frame may explain the observation. |
| **Ambiguous** | The evidence is weak, incomplete or conflicting. |

In the opening example, the call can move up the review queue because it appears in separate recordings. The photograph alone cannot establish which animal made it.

## Field viability

Teams can pilot the platform in one survey area using recordings and photos they already collect. **An unfamiliar flag is a lead for investigation.** Confirming a species still requires expert review and sometimes a return visit.

To judge its value, compare how many useful observations reviewers find per hour with and without the queue. Track false alarms and check a random sample of low-priority clips for unfamiliar calls the system missed.

## Future scope

- **Expand regional coverage.** Test across new forests, seasons and recording conditions, with more examples of rare species and overlapping calls.
- **Learn from expert feedback.** Use verified corrections and field observations to improve recognition and reduce repeated false alarms.
- **Support long-term monitoring.** Track recurring patterns across survey seasons to help conservation teams identify changes worth investigating and plan follow-up visits.
