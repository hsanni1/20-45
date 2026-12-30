# 20:45

This brief was written after the film was finished, to match what was made. The film itself grew out of a short idea and several rounds of feedback.

---

Make a 62-second photorealistic film, 1920x1080 at 24 fps, called 20:45: life before the singularity, and after. One unbroken first-person shot, no cuts, no dialogue. Build everything in code and path trace it. No AI video, no AI images, no stock footage, no downloaded models or textures. It should pass for real footage.

## The idea

The clock is the calendar. 20:44 is the last minute before. 20:45 stands for 2045, the year Ray Kurzweil predicts for the singularity. We start and end at the same desk, in the same seat, with the same view. Everything else has changed.

The viewer must understand that AI caused it.

## The rule

Every problem in the first half has its answer in the second.

| Before | After |
|---|---|
| Night, rain, one tired lamp | A clear morning |
| A traffic jam | A smart highway on exactly the same curve |
| Unpaid bills | "Good morning. Nothing overdue." |
| "Call mum!" | "Mum: see you at 6" |
| A billboard: LIFE. SOON. | A billboard: LIFE. |
| Cold coffee, alone | Fresh coffee, brought by a robot |
| A dying plant | The same plant in bloom |

## Before, 0 to 21.6 s

Widescreen, with black bars.

**0-11 s: the desk.** A flip clock at 20:44. Overdue bills, sticky notes, coins, cold coffee, 4,812 unread emails. Outside, rain and a city stuck in traffic.

**11-14 s: the cause.** The laptop is training an AI. 99.9%, then 100%. "Smarter than every human: YES." "Now improving itself." The version number races from v2 to v1,048,576.

**14 s: the flip.** The clock turns to 20:45 and the world stops. The rain hangs in the air.

**15.7-21.6 s: the black hole.** It opens in the coffee and grows, with a glowing disc and real light bending. It takes the bills, the laptop, the room, then us. Black.

## After, 21.6 to 62 s

**21.6-23.5 s: the raindrop.** One drop hangs in the dark with a whole city upside down inside it. We burst through. The black bars are gone and never come back.

**23.5-29 s: the highway.** We fly low over driverless cars running nose to tail at full speed. Stacked flyovers, a maglev train, signs that say "HUMAN DRIVING 0" and "TRAFFIC JAMS: NONE SINCE 2045".

**31-34 s: the building site.** Slow motion. Robots and people build a tower together. A robot welds, a crew guides a glass panel into place.

**34-39 s: the sky.** We join the flying cars. Then the big view: the megacity, a space elevator, a ship launching.

**39-44 s: the dive.** We turn and race home beside the traffic in the sky.

**44.5-50.5 s: the hospital.** Slow motion again. We glide through a glass ward high above the city. A screen counts cancer cells down to zero: "CANCER: CURED". A robot nurse holds a patient's hand. A girl rings the bell at the end of her treatment, her family around her, under the words "LAST CANCER PATIENT: CURED".

**51-55 s: home.** Past a sky plaza with landing pads, through the open side of a studio, round the back of a robot.

**57-62 s: the desk.** The same seat. A robot hand sets down a coffee. A woman and a robot work together on the terrace. The clock flips one last time: LIFE.

## The look

- Real materials in real light: white ceramic, glass, brushed metal, timber, concrete, greenery
- Before is warm, dim and cluttered. After is bright, open and calm
- Everything looks engineered: seams, bolts, railings, markings, worn edges
- People, doors and trees everywhere, so the scale is clear
- No neon, no holograms, no fantasy. A future that looks like it works

## The sound

Made in code. A quiet room, rain, a ticking clock. A rising hum that cuts dead at the flip. Near silence in the black. Drums, strings, choir and a synth pulse for the city. A lone piano in the hospital, then the full choir when the bell rings. A calm ending with birds.

## How to work

Write one layout file first, with every position, road and moment in it. Block out the whole flight in grey boxes and fix the camera before modelling anything. Then split the city between agents, one part each: robots, people, cars, flying cars, roads, towers, skyline, train and drones, space elevator, building site, hospital, studio. Check every part in its real shot, and render a tiny version of the whole film before the full one.
