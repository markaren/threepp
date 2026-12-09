"""Build the perched white-tailed eagle (havorn, Haliaeetus albicilla): meshes plus materials.

Each piece is (name, Builder, material dict).
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import body as B  # noqa: E402
import feathers as F  # noqa: E402
import parts as P  # noqa: E402
import plumes as W  # noqa: E402
from geo import Builder, lin  # noqa: E402


def materials(tex):
    """What each piece is made of; the perched and the flying bird share it."""
    bill = dict(rough_map=None, roughness=1.0, double=True, vertex=False, clearcoat=(0.35, 0.12))
    return dict(
        plumage=dict(map=tex["atlas"], normal=tex["atlas_normal"], normal_scale=0.7, roughness=0.66,
                     alpha_test=0.45, double=True, specular=0.26),
        skin=dict(roughness=0.85, double=True, specular=0.3),
        beak_upper=dict(bill, map=tex["up"], rough_map=tex["up_rough"]),
        beak_lower=dict(bill, map=tex["low"], rough_map=tex["low_rough"]),
        eyes=dict(map=tex["iris"], roughness=0.30, vertex=False, clearcoat=(1.0, 0.02), env=1.6),
        lids=dict(roughness=0.5, double=True),
        feet=dict(map=tex["scales"], normal=tex["scales_normal"], normal_scale=0.55, roughness=0.44, double=True,
                  repeat=True),
        talons=dict(roughness=0.22, double=True, clearcoat=(0.6, 0.1)),
    )


def greyer(builder, amount):
    """Pull vertex colours toward grey: a wet-coast bird is not orange."""
    lum = lambda c: (c @ (0.2126, 0.7152, 0.0722))[..., None]
    builder.C = [c * (1 - amount) + lum(c) * amount for c in builder.C]


def build(verbose=True):
    t0 = time.time()

    def say(what):
        if verbose:
            print(f"  {what:<10} {time.time() - t0:5.1f} s", flush=True)

    loft = B.Loft()
    colour = B.Colour(loft)
    atlas_rgba, atlas_normal = F.atlas()
    say("atlas")

    plumage = Builder()
    plumage.extend(B.plumage(loft, colour))
    say("contour")
    plumage.extend(B.bristles(loft))
    shell = W.Shell(loft)
    plumage.extend(W.folded_wing(shell, 1, 5))
    plumage.extend(W.folded_wing(shell, -1, 6))
    say("wings")
    plumage.extend(W.tail())
    plumage.extend(W.trousers())
    greyer(plumage, 0.12)
    core = B.core(loft, colour)
    greyer(core, 0.10)
    up, low = P.beak(loft)
    up_map, up_rough = P.beak_textures(True)
    low_map, low_rough = P.beak_textures(False)
    say("head")
    skin, claws = P.feet()
    scale_albedo, scale_normal = P.toe_maps()
    say("feet")

    tex = dict(atlas=atlas_rgba, atlas_normal=atlas_normal, up=up_map, up_rough=up_rough, low=low_map,
               low_rough=low_rough, iris=P.iris_texture(), scales=scale_albedo, scales_normal=scale_normal)
    meshes = dict(plumage=plumage, skin=core, beak_upper=up, beak_lower=low, eyes=P.eyes(loft), lids=P.lids(loft),
                  feet=skin, talons=claws)
    mats = materials(tex)
    pieces = [(name, builder, mats[name]) for name, builder in meshes.items()]
    if verbose:
        total = sum(len(b.arrays()[4]) for _, b, _ in pieces)
        print(f"  {total} triangles, {time.time() - t0:.1f} s", flush=True)
    return pieces, loft


__all__ = ["build", "lin"]
