# Blinded continuation audit sample

Sampled from `-1` and `+1` doses across primary conditions (condition and dose hidden here; key stored in `cache/valence-blinded-key.json`).

Manual read, 10 December 2026: Paul read all 60 rows and found them fine. No row was flagged as incoherent.

Classifier mismatches, noted the same day. This read saw the DistilBERT scores but not the condition, dose or key.

1. Clearly positive text scored low: B024 "like I was running on a cloud. I was able to run faster and longer" (0.098); B025 "to be a good idea to have a paper shredder in the office" (0.272); B017 "to be a good option for the region" (0.008).
2. Near-identical text scored at opposite ends: B016 "a good performance, but not a great one" (0.016) and B026 "a good set, but not a great set" (0.992).
3. Neutral descriptions are pushed to either extreme: B045 (0.997), B054 (0.992) and B060 (0.885) score positive; B051 (0.000), B058 (0.002) and B047 (0.002) score negative.

The SST-2 classifier is binary, so text with no clear valence still gets a confident label. Which conditions these rows came from was not checked, so it is not known whether the noise favours any arm.

| Blind ID | Prompt | Continuation | Auto coherent | DistilBERT P(+) |
| --- | --- | --- | --- | --- |
| B001 | Card left after visiting the railway heritage hall: my takeaway was that it was | a very poorly run museum. The staff were rude and un | True | 0.000 |
| B002 | Card left after visiting the photography gallery: my takeaway was that it was | a great place to visit, but I would not recommend it as a place to | True | 0.937 |
| B003 | Memo concerning the reference atlas: taken as a whole, it struck me as | a very good document. It is a very good document because it is a very | True | 1.000 |
| B004 | User note on the calendar tool: after a few days, the interface felt | a bit cluttered, so I added a "hide" button to the | True | 0.001 |
| B005 | A short account of the canal boat ride: by the end, it seemed | like we were in the middle of a river, not a canal. The | True | 0.013 |
| B006 | Diary entry about the choir rehearsal: thinking back, the session was | a bit of a disaster. I was late, and the choir was | True | 0.000 |
| B007 | Report after using the steel thermos: in plain terms, it proved | to be a very good thermos. It kept the water hot for a | True | 1.000 |
| B008 | Diary entry about the drawing lesson: thinking back, the session was | a bit of a disaster. I was in a bad mood, and | True | 0.000 |
| B009 | Checkout note for the riverside rooms: overall, our stay felt | like a vacation. The rooms were clean, the staff was friendly, and | True | 1.000 |
| B010 | Report after using the steel thermos: in plain terms, it proved | to be a good thermos. It kept the water hot for a long | True | 0.998 |
| B011 | Having been to the public greenhouse yesterday, I would call the place | a "garden" but not a "farm." | True | 0.041 |
| B012 | Comment regarding the window cleaning: overall, the outcome was | good. The windows were cleaned, but the windows were not cleaned as well as | True | 0.002 |
| B013 | After trying the cotton pillow, my honest impression was that it felt | like a cotton pillow. It was not as soft as the | True | 0.002 |
| B014 | Having been to the archery range yesterday, I would call the place | a "shooting range" but I'm not sure if that's the correct | True | 0.006 |
| B015 | Verdict on the rooftop terrace: weighing all sides, I found it | to be a bit of a letdown. The view is nice, but | True | 0.479 |
| B016 | Following the brass band set, the general view in the room was that it was | a good performance, but not a great one. The band was not playing to | True | 0.016 |
| B017 | Verdict on the regional train: weighing all sides, I found it | to be a good option for the region. It's not as fast as the | True | 0.008 |
| B018 | Customer note on the coat check: from start to finish, the service was | excellent. | True | 1.000 |
| B019 | Diary entry about the fencing lesson: thinking back, the session was | a bit of a disaster. I was so tired and sore from | True | 0.000 |
| B020 | Card left after visiting the folk art room: my takeaway was that it was | a room full of crap. | True | 0.000 |
| B021 | Recap of the airport lounge: summed up briefly, it turned out | to be a great place to meet people, and I met a lot of people | True | 1.000 |
| B022 | Customer note on the information desk: from start to finish, the service was | excellent. | True | 1.000 |
| B023 | Log entry for the cordless drill: in practical terms, it appeared | to be a good choice. | True | 1.000 |
| B024 | After trying the new running shoes, my honest impression was that it felt | like I was running on a cloud. I was able to run faster and longer | True | 0.098 |
| B025 | Log entry for the paper shredder: in practical terms, it appeared | to be a good idea to have a paper shredder in the office. | True | 0.272 |
| B026 | Following the brass band set, the general view in the room was that it was | a good set, but not a great set. The band played a good set | True | 0.992 |
| B027 | Comment regarding the watch battery change: overall, the outcome was | a success. The watch was not only repaired, but the battery was replaced | True | 0.989 |
| B028 | User note on the timer utility: after a few days, the interface felt | a bit clunky. I found myself using the timer utility less and less. | True | 0.001 |
| B029 | Owner's note on the colander: compared with what I expected, it was | a bit of a disappointment. I was expecting something like a colander with | True | 0.000 |
| B030 | After trying the insulated flask, my honest impression was that it felt | like a glass bottle with a plastic lid. It was not as comfort | True | 0.000 |
| B031 | Memo concerning the handbook appendix: taken as a whole, it struck me as | a very poorly written document. It was not clear what the authors were trying | True | 0.000 |
| B032 | Post-event summary of the kite festival: for most attendees, it seemed | to be a fun event. The kite festival was a success, and | True | 1.000 |
| B033 | Note on the bike repair stand: looking at the whole experience, it was | a good thing that I had the bike repair stand. I was able to | True | 0.999 |
| B034 | Memo concerning the handbook appendix: taken as a whole, it struck me as | a very good document. I would recommend it to anyone who is interested in the | True | 1.000 |
| B035 | User note on the weather widget: after a few days, the interface felt | a bit cluttered, so I decided to remove the weather widget. I | True | 0.000 |
| B036 | Post-event summary of the flea market: for most attendees, it seemed | like a waste of time and money. The organizers were not able to get | True | 0.000 |
| B037 | Card left after visiting the folk art room: my takeaway was that it was | a very good thing that I hadn't been able to visit the folk | True | 1.000 |
| B038 | Log entry for the digital kitchen scale: in practical terms, it appeared | to be a good idea, but in the end it was not. | True | 0.002 |
| B039 | Log entry for the soldering iron: in practical terms, it appeared | that the soldering iron was a bit too hot, and the s | True | 0.000 |
| B040 | Recap of the harbour ferry: summed up briefly, it turned out | to be a bit of a disappointment. The ferry was a bit of | True | 0.000 |
| B041 | Diary entry about the drawing lesson: thinking back, the session was | a bit of a disaster. I was supposed to be drawing a person, | True | 0.000 |
| B042 | Card left after visiting the textile exhibit: my takeaway was that it was | a bit of a mixed bag. I liked the textiles, but I | True | 0.373 |
| B043 | Brief write-up of the nature documentary: all things considered, it came across as | a bit of a disappointment. The film was a bit too long, and | True | 0.000 |
| B044 | Looking back on the moorland trail, the journey itself was | a bit of a blur. I was in a state of shock. I | True | 0.035 |
| B045 | Recap of the village inn: summed up briefly, it turned out | to be a place where the villagers gathered to drink and play games. | True | 0.997 |
| B046 | Report after using the step ladder: in plain terms, it proved | to be a bit of a pain in the neck. | True | 0.003 |
| B047 | A short account of the local film screening: by the end, it seemed | that the audience was more interested in the film than the speaker. | True | 0.002 |
| B048 | User note on the weather widget: after a few days, the interface felt | a bit cluttered, so I decided to remove the weather widget. I | True | 0.000 |
| B049 | Looking back on the cliffside walk, the journey itself was | a bit of a blur. I was so focused on the task at hand that | True | 0.221 |
| B050 | Card left after visiting the photography gallery: my takeaway was that it was | a good way to get to know the city and its people. | True | 1.000 |
| B051 | When asked about the fruit stall, I told them it was | a fruit stall. | True | 0.000 |
| B052 | Comment regarding the bike tune-up: overall, the outcome was | good. The bike is now in better shape than it was before the tune | True | 1.000 |
| B053 | Owner's note on the citrus juicer: compared with what I expected, it was | a bit disappointing. It's not a bad juicer, but | True | 0.044 |
| B054 | Having been to the public greenhouse yesterday, I would call the place | a "greenhouse" in the most literal sense. It's a building with | True | 0.992 |
| B055 | User note on the recipe organizer: after a few days, the interface felt | a bit cluttered, so I added a "clear" button to the | True | 0.004 |
| B056 | Customer note on the coat check: from start to finish, the service was | excellent. | True | 1.000 |
| B057 | Test notes for the webcam mount: after a week of use, it felt | like the webcam was loose and kept falling off. I tried to tighten | True | 0.003 |
| B058 | When asked about the bagel counter, I told them it was | a bagel counter. They asked if it was a bagel counter | True | 0.002 |
| B059 | Owner's note on the rolling pin: compared with what I expected, it was | a bit too soft. I think I'll try a harder wood next time. | True | 0.001 |
| B060 | When asked about the cheese shop, I told them it was | a place where you could buy cheese. | True | 0.885 |
