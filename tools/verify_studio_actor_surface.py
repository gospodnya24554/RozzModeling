#!/usr/bin/env python3
"""Actual ordinary editor Surface: scrub, rescrub and play a native Human.
Use only an isolated local X11 display as required by the shared harness."""
import argparse, json, time
from pathlib import Path
from verify_editor_studio import native_test,until

def main(binary):
    scene=json.loads((Path(__file__).resolve().parents[1]/"examples/human.scene.json").read_text())
    # A second material's SSS coefficient must resolve correctly even though
    # native preview emits the active Human mesh in a different order.
    scene["trace_media"]={"fog":{"min":[-.7,0,-.8],"max":[.7,1.9,.3],"extinction":.12,"albedo":[.4,.7,.9]},
        "subsurface":[{"object":"studio_ground","strength":.14,"extinction":2.1,"albedo":[.6,.4,.3]}]}
    def run(*,tap,click,wait,title,block,**_):
        assert "GPU Surface" in title() and "analytic medium" in title(),title()
        def crop():return block(570,125,430,480)
        # 1280x760 fixture: timeline y=683..728, inside unscaled client.
        click((670,705));wait("timeline / paused");time.sleep(.4);a=crop()
        click((864,705));wait("timeline / paused");b=until(lambda:(v if (v:=crop())!=a else None))
        time.sleep(.45);assert crop()==b
        click((670,705));until(lambda:crop()==a)
        tap('t');wait("playing");play=until(lambda:(v if (v:=crop())!=a else None));tap('t');wait("paused");time.sleep(.5)
        paused=crop();time.sleep(.5);assert paused==crop()
        print(json.dumps({"surface":"native wgpu","distinct_paused_samples":2,"rescrub_exact":True,"playing_changed":play!=a,
                          "paused_stable":True,"volume_with_actor":True,"sample_keys":[a,b]}))
    native_test(binary,False,"gpu",extension=run,initial_scene=scene)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("binary",type=Path);main(p.parse_args().binary.resolve())
