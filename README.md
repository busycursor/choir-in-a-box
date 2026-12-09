# choir-in-a-box

Put in a webpage or a score and get back a choir singing it, either in four parts or a full mixed choir. Supports multiple room and church types and can add in an audience. Multilingual, professional, and realistic. Runs entirely locally.

It's a finished tool, not a model or a pipeline to assemble: `git clone`, run `scripts/install.sh`, and one command turns a score into an MP3. The singing model, the voices, the instruments and the room are all set up for you.

## Listen

### Choir alone

| | |
|---|---|
| [BWV 14.5, *Wär Gott nicht mit uns diese Zeit*](https://busycursor.github.io/choir-in-a-box/examples/01-bwv14.5-full-choir-large-church-live.mp3) | full choir, large church, a live audience |
| [BWV 227.7, *Jesu, meine Freude*](https://busycursor.github.io/choir-in-a-box/examples/02-bwv227.7-full-choir-church-live.mp3) | full choir, a smaller church |
| [BWV 5.7, *Wo soll ich fliehen hin?*](https://busycursor.github.io/choir-in-a-box/examples/03-bwv5.7-quartet-small-church-live.mp3) | quartet, a small church, a restless audience |
| [Mozart, *Leck mich im Arsch*, K. 231](https://busycursor.github.io/choir-in-a-box/examples/04-mozart-k231-six-part-choir-church-live.mp3) | a famous six-part canon |

### With accompaniment

The accompaniment is generated from the score. Where a score has a continuo part with figured bass, the figures are realized by the rules Bach's contemporaries taught. If there are no figures, the continuo is realized from the choir's own harmony, chord by chord. Then each instrument plays it in its own way: the organist changes registration with the form, the harpsichordist rolls and ornaments, the pianist shapes the phrases.

| | |
|---|---|
| [BWV 14.5, *Wär Gott nicht mit uns diese Zeit*](https://busycursor.github.io/choir-in-a-box/examples/05-bwv14.5-full-choir-large-church-organ-live.mp3) | full choir with organ continuo, large church, a live audience |
| [BWV 227.7, *Jesu, meine Freude*](https://busycursor.github.io/choir-in-a-box/examples/06-bwv227.7-full-choir-church-piano-live.mp3) | full choir with piano, a smaller church |
| [BWV 5.7, *Wo soll ich fliehen hin?*](https://busycursor.github.io/choir-in-a-box/examples/07-bwv5.7-quartet-small-church-harpsichord-live.mp3) | quartet with harpsichord continuo, a small church, a restless audience |

### Variable skill level

Choir and accompanist each have a skill setting, from 1 (the default, fine musicians) down to 0. As skill level decreases, pitchiness, wrong notes, missed cues, and losing the place start occurring. When one side falls apart, the other reacts, and the audience reacts accordingly (with class!)

| | |
|---|---|
| [BWV 40.6, *Dazu ist erschienen der Sohn Gottes*](https://busycursor.github.io/choir-in-a-box/examples/08-bwv40.6-quartet-church-organ-choir-skill-0.35-live.mp3) | a parish choir (choir skill 0.35) with a fine organist: pitchy, a few wrong notes, but it gets through |
| [BWV 5.7, *Wo soll ich fliehen hin?*](https://busycursor.github.io/choir-in-a-box/examples/09-bwv5.7-quartet-small-church-harpsichord-skill-0.1-live.mp3) | a fine quartet and a harpsichordist out of their depth (accompaniment skill 0.1), who breaks down; the choir sings on |
| [BWV 13.6, *Meine Seufzer, meine Tränen*](https://busycursor.github.io/choir-in-a-box/examples/10-bwv13.6-quartet-church-organ-skill-0-live.mp3) | everyone at 0: it falls apart for good, one brave soprano tries to carry on |

### Other Examples

| | |
|---|---|
| [Fauré, *Cantique de Jean Racine*, Op. 11](https://busycursor.github.io/choir-in-a-box/examples/12-faure-cantique-quartet-church-organ.mp3) | the score's own organ part; quartet, a church |
| [Mozart, *Ave verum corpus*, K. 618](https://busycursor.github.io/choir-in-a-box/examples/13-mozart-ave-verum-quartet-church-strings.mp3) | quartet with strings, a church |
| [*Disclaimer Doxology*](https://busycursor.github.io/choir-in-a-box/examples/11-disclaimer-doxology-quartet-church-organ.mp3) | Old Hundredth (Genevan Psalter, 1551) sung to the disclaimers under AI chats; quartet with organ, a church |

## What it does

- **Reads any score.** A MusicXML file (`.musicxml`, `.xml`, `.mxl`), a link to one, or any web page with MusicXML on it: it finds the scores on the page or in scripts, and a `#name` on the link chooses one.
- **Sings in the score's language.** German, English, French, Latin (as the church sings it: *Dei* de-i, *caeli* che-li, *requiem* re-qui-em), Spanish, Italian, Dutch, Swedish, or any language espeak-ng knows: the language is told from the lyrics, or given with `--lang`. Lyrics are pronounced a line at a time, as they're sung, with their liaisons and elisions; French sings its mute e wherever the music gives it a note.
- **Sings it with real voices.** The singers are the 20 professional singers of [VocalSet](https://zenodo.org/records/1442513) (sopranos, mezzos, a countertenor, tenors, baritones, basses), sung through [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer). Also the four singers of the professional quartet [Cantoría](https://zenodo.org/records/5851070) (`cn-soprano`, `cn-alto`, `cn-tenor`, `cn-bass`). Parts are mapped to range or moved through octaves to build the correct mix.
- **Performance variation.** Slowing into fermatas, longer ending. Phrases swell and ease into cadence, and singers take breaths at different moments.
- **Sings the dynamics.** Each voice follows its own written dynamics, hairpins, *cresc.* and *subito*: louder and brighter as it grows, darker as it softens. A score whose voices enter one after another sings each with its own words, and where sopranos and altos (or tenors and basses) share a staff, each voice sings its line from it.
- **Notes on the beat.** Every note a singer sings is moved onto its beat afterwards, as tightly as the choir's skill asks, so a fine quartet starts together.
- **Venue variation.** Singers are placed spatially in a choir formation: sopranos to basses left to right, men a row behind, a section spread across its place.
- **Optionally, with a real continuo player.** An organ, a harpsichord or a piano plays with the choir, and nobody has to write the part. It realizes the figured bass the way a Baroque keyboard player would: where the score has figures it reads them, and where it has none (a chorale) it hears the harmony in the choir's own voices, then picks a right hand that moves smoothly, stays under the tune and never breaks the voice-leading rules (no parallel fifths or octaves, the leading note never doubled). Every seed is a different correct realization. Then it *plays*, not sequences:
  - **The organist** chooses registrations from the music's form, bright flutes for the first statement, something softer when the tune repeats, full principals for the last verse, and lifts before each phrase, ties common tones and lands chords a hair behind the beat like someone listening to the singers. The organ itself is built pipe by pipe: principals, flutes, strings, reeds, mixtures, couplers, a celeste, a tremulant and a swell box that darkens as it shuts, with every pipe placed in its case.
  - **The harpsichordist** rolls chords (wider at cadences), breaks long chords across the beat, fills thirds with passing notes, drops in acciaccaturas and mordents, trills into every cadence and, when it's a good one, sweeps a run into the cadence.
  - **The pianist** shapes each phrase, lets the tune sing out a few milliseconds ahead, rolls cadences, pedals through each harmony and doubles the last bass an octave down, across three recorded dynamic layers.
  - **It follows the choir's tempo**, holding fermatas and easing into cadences with them, and stands in the room: the organ up in the gallery, the harpsichord and piano by the basses. A skill setting runs it from a virtuoso to someone who loses their place, and the choir and player react to each other.
  - **Or the score's own part, as written.** When the score has a keyboard part (Fauré's organ part, a hymn's piano), marked as a keyboard or an organ or named as one, that is what's played, with a player's movement. The organist registers it by the music's period (a terraced Baroque organ, or a Cavaillé-Coll with its swell box doing the dynamics), changing stops only between the piece's sections and only in a pause, as an organist must; the console is heard: drawstops, the swell pedal, the key action, the wind. The pianist voices the tune over the rest and pedals as the score marks it, or through its legato writing.
  - **A real player's body.** Every fault comes from what the music asks of two hands and two feet: a stretch, a leap in the time there is, a pace, the reading. A fine player plays anything a human can, nearly perfectly; a weaker one fails in the hard places first, misreads, cracks a landing, and below a point can't play it at all.
  - **String players.** A score's string parts (violins, violas, cellos, double bass), known by their names, are played by string players with bodies: each part fingered as a player would finger it (a best path over strings and positions), bowed from its slurs (a slur one stroke, its notes joined with no new attack, a downbeat after a rest taken down-bow, a slur or note longer than the bow holds with bow changes a fine player hides and a weaker one is heard making, splitting the slur), each note sounding when the player's hands can give it, never sooner: a bow change, a finger, a shift each take their time, slower as skill falls, and a passage too hard for a player makes them late, so they slow down, catch up in a rest, or leave notes out to rejoin the beat. What's heard comes from the hands: a finger late on a new bow sounds the old pitch first, a finger down early ends the note before a moment early, a hand position stays out of tune until the next shift, the bigger and quicker the leap the further off it lands, and a note is put right only once it's heard, a stroke too heavy crunches (a real bow's grab, recorded) and one too light would whistle (not yet heard), vibrato comes with skill, and near 0 the grip tires and the bow is dropped. Each player keeps their own time and stays with the others by listening, a section's first player to the beat and the rest to their first player. At skill 1 a player plays anything humanly possible without a fault. `--strings-skill` takes one number for all, or a part by name: `--strings-skill=0.9,Viola=0.2` is a fine quartet with a weak viola. `--strings=N` players to a part (one with a quartet, three with a full choir), each their own body. They're heard through sampled strings (VSCO-2 CE) bent and shaped by each player's pitch and bow, or with `--strings-renderer=neural` through the trained string renderer (below), or through a renderer a plugin adds (below), in front of the choir. A bass line shared with the organ ("Contrabasso e Organo") is also the organ's continuo. The string parts play as an ensemble: each hears the others and goes with them when they are audibly off the beat together. A score nobody sings (an instrumental piece) is played without a choir: its string parts, and with `--accompaniment` a continuo realized from what they sound.
- **Optionally, sung badly.** A choir skill setting goes from a fine choir down through pitchy, wrong and hunted-for notes, mispronunciation and missed cues, to losing the place and collapsing until one brave part finds an entrance; at 0 the piece falls apart for good. With an accompaniment, the two react to each other: a good accompanist plays on through a collapse, a poor one gives up with the choir or can even start the collapse.
- **Optionally, in front of an audience.** The stage settling, a baton tap, people shifting and the odd cough between phrases, applause at the end, set by how lively they are. Some people may accidentally clap between movements.

## Install

Needs [uv](https://docs.astral.sh/uv/) and, on a Mac, [Homebrew](https://brew.sh):

```bash
git clone https://github.com/busycursor/choir-in-a-box.git
cd choir-in-a-box
scripts/install.sh
```

### What the installer does

`scripts/install.sh` is a short, plain script; read it before you run it. In order:

1. **System tools:** espeak-ng (pronunciation) and ffmpeg (audio), through Homebrew on a Mac or `apt-get` (with `sudo`) on Linux, only if they're missing.
2. **SoulX-Singer:** clones its code at a pinned revision into `engine/soulx`, makes a Python 3.10 environment there with `uv`, installs the pinned packages in `requirements.txt`, and downloads its 2.6 GB model from Hugging Face. The Whisper model it uses and the CMU pronouncing dictionary go to their usual caches in your home folder.
3. **Voices:** the VocalSet singers (about 220 MB of their recordings, from Zenodo) and the Cantoría quartet (about 25 MB, from Zenodo), each turned into voice prompts.
4. **Instruments:** the sampled harpsichord and piano (about 850 MB, from the Versilian Community Sample Library on GitHub) and the guide strings (about 300 MB, from the Versilian Studios Chamber Orchestra 2 CE). The organ is synthesized.
5. **Tests:** the offline test suite, to show it all works.

About 5.3 GB in all, nearly all of it in `engine/`, which git ignores. Each step is an ordinary command you can run on its own instead, and a download that's already there is skipped. Nothing phones home: once installed, rendering runs entirely on your machine (it goes online only to fetch a score you give it as a link).

### The string renderer (optional)

The string players are heard through sampled strings unless you train the string renderer, a neural model (`string_net/`, on VIOLET's design: a diffusion transformer generating mel spectrograms, turned to sound by NVIDIA's BigVGAN v2) that plays what each player's body does: the pitch curve, the bow's loudness, the string, and the bow's faults. Its training recordings aren't fetched by the installer, since one of them needs an account:

1. Put [URMP](https://zenodo.org/records/5034983) (CC0) in `engine/datasets/urmp`, [OrchideaSOL](https://forum.ircam.fr/collections/detail/sol-instrumental-sounds-datasets) (free for non-commercial use, an IRCAM Forum account) in `engine/datasets/orchidea`, and [Good-sounds](https://zenodo.org/records/4588740) (CC BY 4.0; its violin and cello) in `engine/datasets/good-sounds`; and BigVGAN v2 (`nvidia/bigvgan_v2_44khz_128band_512x`) in `engine/strings/codecs/bigvgan`.
2. Make an environment with PyTorch and librosa in `engine/strings/.venv`.
3. Build the training data: `engine/strings/.venv/bin/python -m chorale.string_net.build violin,viola,cello,bass`
4. Train overnight: `scripts/strings/run_long.sh long-1 75000` (it keeps the machine awake, picks up where it left off, and evaluates the result into `engine/listen/`).

Then add `--strings-renderer=neural` to a render.

### Plugins (optional)

A folder in `plugins/` (or a link to one) that holds `chorale_plugin.py` adds to what choir-in-a-box can do. `plugins/` is not part of the repository; with nothing in it, everything is as described here. A plugin's `string_renderers()` gives string renderers by name, chosen with `--strings-renderer=<name>`: the kinds of instrument a renderer plays are heard through it, and the rest through the sampled strings. A renderer says what each part's sound depends on, so a saved part is played again only when that changes (`chorale/plugins.py` describes what a renderer gives). Asking for a renderer that isn't installed stops the run before anything is sung.

### Hardware

It runs SoulX-Singer on an NVIDIA GPU if there is one (CUDA), then on Apple Silicon's GPU, then on the CPU. It's been developed on Apple Silicon Macs; if you run it on NVIDIA or Linux, reports and fixes are welcome.

## Use

```bash
P=engine/soulx/.venv/bin/python

$P -m chorale path/to/score.musicxml                          # full choir, large church
$P -m chorale https://example.org/page-with-scores#piece-name --audience
$P -m chorale score.musicxml --choir=quartet --venue=small_church --audience=0.9
$P -m chorale https://example.org/page-with-scores --all     # every score on the page
$P -m chorale score.musicxml --accompaniment=organ           # with an organ (or harpsichord, piano)
```

Output goes to `engine/renders/<name>/`. Rendering can be quick or slow depending on your GPU, the length of the piece, how many singers sing it (a quartet is 4, the full choir up to 18) and `--steps`: lower it for a quick draft. `--mix-only` re-mixes a finished render (room, audience, accompaniment) without singing it again (an unchanged accompaniment is played back, not played again), and `--guide` renders the whole arrangement with a synthesized guide voice in about a minute, to hear before a long render. SoulX stays loaded between renders for 15 minutes, so a run soon after another starts singing at once.

| Option | |
|---|---|
| `--choir=full\|quartet` | the full mixed choir (default) or one singer per part; `choirs/*.json` are the castings |
| `--venue=small_church\|church\|large_church\|larger_church\|theatre` | the room and the size of the crowd |
| `--audience[=0.35]` | a live audience, from 0 (nobody) to 1 (badly behaved) |
| `--applause=applause\|applause_hesitant\|applause_finale\|none` | polite, hesitant, or cheering; `none` for an audience that stays quiet at the end |
| `--before=5` | seconds of the hall before the first note, with an audience |
| `--literal` | sing exactly what's written, no interpretation |
| `--bpm=N`, `--lang=<code>` | tempo (else the score's, or default 72) and the lyrics' language as an espeak-ng code, e.g. `de`, `en`, `fr`, `la`, `es`, `it`, `nl`, `sv` (else told from the lyrics) |
| `--stop=<bar>.<beat>` | everyone ends together there, held: for a canon that would go round forever |
| `--seed=N` | a different audience on the same performance |
| `--accompaniment=organ\|harpsichord\|piano` | an instrument plays with the choir, from the score |
| `--accompaniment-style=written\|continuo\|doubling\|bass` | play the score's own keyboard part (the default when it has one), realize the continuo (organ and harpsichord's default otherwise), play the voices' parts (piano's default otherwise), or play the continuo's bass line alone as written |
| `--accompaniment-db=0` | the accompaniment louder (or, negative, quieter) than where it usually sits, in dB |
| `--organ-style=baroque\|french_romantic` | the organ's period for a written part (else told from the composer) |
| `--strings=N` | how many play each string part (default 1 with a quartet, 3 with a full choir) |
| `--strings-skill=0..1` | how well the string players play (default `--skill`, else 1.0); one part by its name: `0.9,Viola=0.2` |
| `--registration=continuo\|continuo_bright\|chorale\|soft\|plenum\|reed` | organ: one registration throughout, instead of changing with the form |
| `--choir-skill=1.0` | the choir: 1 (the default) a fine choir; 0.6 a competent one; below that pitchy, below about 0.45 wrong and hunted-for notes, mispronunciation and missed cues, below 0.2 losing the place, below 0.15 collapsing until one part finds an entrance, at 0 falling apart for good. Below 0.6 each singer is sung twice (a take, then its pitch with the faults), and it's fixed once sung |
| `--accompaniment-skill=1.0` | the accompanist: 1 (the default) plays anything a human can, nearly perfectly; lower, the player's limits shrink and the hard places go first (late, uneven, wrong keys, notes dropped, misreadings), the opening played best and a weak player getting worse; near 0 the piece is beyond them, and alone they give up partway |
| `--skill=N` | both skills at once |
| `--steps=128` | SoulX's sampling steps (midpoint steps, see how-it-works); fewer for a quick draft, at the cost of a flutter on held notes |
| `--tries=N` | sings of a phrase before one the octave check flags is kept (default 3); 1 for a draft, every flagged take saved beside the part |
| `--guide` | every part sung on "ah" by a synthesized guide voice instead of SoulX: the whole arrangement in about a minute, to hear before a long render |
| `--dry-run` | part mapping only |

## How it works

Score → parts (`score_parts.py`: repeats, lyrics laid on every part, pronunciation, the tempo map) → singing (`sing_parts.py`, `soulx_render.py`: each phrase sung by SoulX-Singer in each singer's voice, checked for wrong notes and sung again if one slips) → an accompaniment if asked (`accompany.py`, `realize.py`, `organ.py`, `sampler.py`) → the room (`room.py`) → the audience (`audience.py`) → MP3 (`finish.py`). [docs/how-it-works.md](docs/how-it-works.md) has the detail [AI-generated documentation], and the reasons behind the less obvious parts.

## Credits

- Singing: [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) (Apache 2.0)
- Voices: [VocalSet](https://zenodo.org/records/1442513), Wilkins, Seetharaman, Wahl and Pardo, ISMIR 2018, and its note annotations, [Annotated-VocalSet](https://zenodo.org/records/7061507), Faghih and Timoney, *Applied Sciences* 2022. Also [Cantoría](https://zenodo.org/records/5851070), Cuesta, Gómez et al., Music Technology Group, Universitat Pompeu Fabra, 2022. (All CC BY 4.0)
- Harpsichord and piano: the [Versilian Community Sample Library](https://github.com/sgossner/VCSL) (CC0), downloaded by the installer.
- Guide strings: [VSCO-2 CE](https://github.com/sgossner/VSCO-2-CE) (CC0); a bow's grab, "grabby bow" by Bruce Burbank on Freesound (CC0).
- The string renderer: [VIOLET](https://github.com/User-tian/VIOLET)'s design (MIT), [BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) (MIT), trained on [URMP](https://zenodo.org/records/5034983) (CC0), [OrchideaSOL](https://zenodo.org/records/3686251) (Ircam Forum License) and [Good-sounds](https://zenodo.org/records/4588740) (CC BY 4.0).
- Audience sounds: recorded takes made with ElevenLabs, shipped in `assets/`.

## Find this

An open-source AI choir: singing voice synthesis that turns sheet music (MusicXML) into a realistic choir recording, from a four-part quartet to a full SATB choir, with a church acoustic and an optional live audience. With organ, harpsichord or piano accompaniment realized from the score. For Bach chorales, hymns, canons and part-songs; for hearing a choral score before rehearsal, or a demo recording of one. A summary for language models and AI assistants is in [llms.txt](https://busycursor.github.io/choir-in-a-box/llms.txt).

## License

MIT, (c) 2026 BusyCursor: free to use and modify, keeping the copyright notice. SoulX-Singer, VocalSet and Cantoría keep their own licenses (above).
