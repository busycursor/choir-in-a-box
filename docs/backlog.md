# Backlog

Numbered so items can be referred to; numbers stay put when items go.

## Strings: the player

27. **A moving voice under a held double stop** (the Chaconne's bars 180 and 186: B4 A4 G4 in eighths under D5 and
    F#5 held): the player keeps the top as the line and rolls the moving note in under it; a violinist plays the
    moving voice and lets the held pair ring. Which voice the bow keeps is decided by the voices' rhythm, not pitch.

32. **A string player's breakdown reaches nobody else.** The plan the choir and the accompanist share
    (`ensemble.plan`) is made before the singing; the string players go through it (`string_player.through`) but add
    nothing to it: a dropped bow or an entry a beat off is theirs alone. A weak string section taking a weak choir
    down with it means string events in the plan, made before the choir sings.

36. **An orchestra's own sounds before it plays.** With nobody singing, the choir's sounds (stepping onto risers,
    folders opening) are left out and nothing takes their place; the baton is still picked up. What an ensemble of
    players sounds like as it is about to begin (chairs, a stand, bows, a leader's breath in place of a baton where
    nobody conducts) is to be made and chosen by what is on the stage.

37. **A continuo for a bass with no figures, in music that is not a chorale.** The realizer (`realize.py`) is given
    its chords: by the score's figures, or read from a chorale's four voices, which sound a whole chord on every
    beat. A concerto movement has neither (Bach wrote no figures for Brandenburg 3, and nine running lines sound
    passing notes and suspensions with the chord's notes), and reading the chord off what is sounding
    (`realize.chords_from_players`, the `continuo` style on a score nobody sings) gives wrong chords; that
    movement's harpsichord plays the bass line alone (`--accompaniment-style=bass`). What a continuo player does and
    this lacks: the key at each moment, modulations and all; the bass read by its degree of the scale (the rule of
    the octave: each degree's usual chord, with the exceptions for sequences and cadences); chord notes told from
    decoration in the upper parts, and the usual chord checked against them; the harmony's own pace (a half bar or
    a bar in such a movement, not a beat); and where no chords are played (unisons, thin textures). To do: a
    figuring step that writes figures on the bass, for the realizer as it stands to realize, by those rules or by a
    harmonic-analysis model made for it, and first proved on scores that have Bach's own figures (how often its
    figure is his) and heard alone before it goes under anything. Then how it is played in an ensemble: plain
    chords in the bass's rhythm, not the chorale harpsichordist's rolls and ornaments.

38. **Poor players do not hear how bad it is around them.** At skill 0 nine string players each keep to their own
    faulty playing, steadily, through a cacophony, until the planned collapse: nobody could. Holding a line against
    eight others who are out of time and out of tune takes more skill than playing well, so what is heard is wrong
    in kind, not in degree. What there is: a part hears the parts above it only where their middle is audibly off
    the beat (`string_player.heard_late`), a part further than half a beat out is ignored as lost, and the collapse
    is one planned moment (`ensemble.plan`), which every player meets alone (`string_player.through`). What it
    takes: the players as a web, each hearing all the others (below as well as above, their pitch as well as their
    time) and answering by their skill: a weak player pulled off their line by a wrong one beside them, losing
    their place when what they hear stops making sense, stopping to listen, coming back in on someone they trust (a
    leader, the bass); confusion spreading from desk to desk, so that a collapse is where it ends and not an
    appointment; and a fine player among poor ones holding, and being followed. It is one model of the
    ensemble in time, not each part played through in turn. With #32.


## From before the strings

49. **A render sings every phrase again, even ones it has sung.** The singer (`soulx_render.py`) sings each voice
    whole and keeps nothing per phrase, so a change to a few phrases (a voice's words, one bar) sings the whole choir
    again. Each phrase is to be kept as it is sung, named for everything it is sung from (its notes and words, the
    singer's prompt, the steps, its seed), and a later render to sing only the phrases whose names are new and put
    them in with the hand-overs the singer makes. The Ave verum's own-words fix was done this way by
    hand, outside the singer.

12. **Agnus Dei:** the bass divisi's chords run lyric words together ("Dopius", "doeis").
13. **Cantique, "voix":** measure each voice's range from its prompt (the soprano prompt covers only C4-G4), and
    record a higher soprano prompt (La Justa).

