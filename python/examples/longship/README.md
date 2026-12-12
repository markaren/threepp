# Longship in a storm

A longship reaching down the Lofoten wall in a severe gale, on the `VulkanRenderer`. The ship, her people, the sail and
the sea are made in code; the mountains are the real ones, from Kartverket's elevation model.

    python play.py               # live
    python film.py --rough       # the film, small; without --rough 1920 x 1080 at 60
    python film.py --stills      # frames of it as pictures

| In `play.py` | |
|---|---|
| Drag, wheel | orbit and zoom; the camera sails along and never goes under |
| 1 .. 5 | to windward, off her lee bow, the light behind her, from the air, astern |
| 6 | at the helm |
| Space | hold the sea still |

Some 60 to 75 frames a second at 1920 x 1080 on an RTX 5080. The first run carves the dragon and the crew (half a minute),
builds the eagle (twenty seconds) and fetches a sky and two textures from Poly Haven.

## How it is made

| File | |
|---|---|
| `hull.py` | clinker planking, posts, ribs, decks, mast and gear from lines, after the Gokstad and Skuldelev finds; 2,900 clench nails |
| `carve.py` | the dragon and the crew, as signed distance fields and marching cubes |
| `paint.py` | wood, iron, rope, wool, shields, the striped sail |
| `rig.py` | yard, shrouds, sheets, bowline, and the sail: a `ClothMesh` that is pressed full over the crests and goes soft in the troughs, where there is less wind |
| `voyage.py` | how she goes: the water's height is read along both sides and pushes on each station, and the water takes her along as the waves move it, so the foam goes by at her own speed. The sail leans her over, and a crest that breaks on her side shoves her, heels her and is thrown back off her planking as spray and as a wave. Astern she leaves a wake |
| `bird.py` | the sea eagle that keeps her company, from [`scripts/eagle`](../../../scripts/eagle): how she sweeps across the gale, leans into her turns, rides the air over the waves and beats when she must |
| `mountains.py` | cuts the wall by Reine out of a 1 m elevation model (10 m outside it), as fine as a pixel is at each distance: four million points, with snow, rock, scree and heath by height, slope and shelter |
| `weather.py` | the sky, darker where it is heavy and open low over the sea |
| `longship.py` | all of it together: `World(renderer)`, then `step(dt)` and `render(camera)` |

The spray is `threepp.ParticleField.create_spray()`, and works for anything that throws water: give it an `ocean` and its
breaking crests throw, give it lines (`set_sources`) and they do, and tell it what stands in the way (`set_panels`).

    spray = tp.ParticleField.create_spray(1_000_000)      # room for what is thrown in three seconds, or the oldest goes early
    spray.spray.ocean = ocean
    scene.add(spray)

## Credits

Mountains: Nasjonal høydemodell, © Kartverket, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They come from a
region pack that is not in this repository (`mountains.py` says which files it reads); without it there is open sea all
round. Sky `overcast_soil_puresky` and textures `rough_wood`, `rust_coarse_01`: [Poly Haven](https://polyhaven.com), CC0.
