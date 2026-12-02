"""The string renderer: a neural model that plays a string player's performance (string_player.Played) as sound.

It's VIOLET's design (Tian et al. 2026, "VIOLET: High-Fidelity Violin Synthesis with Techniques and Dynamics", MIT
code): a transformer that generates audio frames by rectified flow, guided frame by frame. What guides it here is
what the player's body decides, not notes: the pitch curve (intonation, vibrato, slides, late fingers), the bow's
loudness and its changes, the string, the instrument, the technique, and whether the bow is faulting. The frames are
mel spectrograms, turned to sound by NVIDIA's BigVGAN v2 (MIT), which passes real string recordings through
unchanged to the ear.

features.py measures those guiding curves from recordings for training; the player's output gives them at render.
"""
