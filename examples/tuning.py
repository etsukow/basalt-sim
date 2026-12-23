"""Write a synthetic one-window benchmark into a fresh directory."""
import hashlib
import json
from pathlib import Path
import sys
from basalt_sim.capture import GPU, HOST
from basalt_sim.tape import HEADER, STEP, ROUTE


def demo(root):
    root.mkdir()
    def save(name,obj):
        (root/name).write_text(json.dumps(obj,indent=2)+"\n")

    save("hardware.json",dict(version=1,devices=dict(cpu={},main={},side={},link=dict(gb_s=10))))
    save("settings.json",dict(slots=16,policy="lru",workers=8,density=40))
    save("metadata.json",dict(requests=[dict(case="demo",tokens=1,gpu=28,host=28)],
                              resident_mib={},link_gb_s=10))
    tape=bytearray(HEADER.pack(1,28)+STEP.pack(6,1,0,1,0,17,0,0,0,101,0,0,0))
    with (root/"gpu.bin").open("xb") as gpu,(root/"host.bin").open("xb") as host:
        for i in range(28):
            t=30000*i+1
            picks=[0,1]+list(range(32770,32778))+[0]*30
            gpu.write(GPU.pack(t,t+10000,20000,i+1,i,1,*picks))
            host.write(HOST.pack(t,t+1000,t+16000,t+23000,t+26000,i+1,2,1.,9.,2.,i,1))
            tape.extend(ROUTE.pack(i,1,*range(40),*([.1]*40)))
    (root/"windows.csv").write_text("0,1,1,0,2,1,1,1000001,1100001,28,28\n")
    (root/"tape.bin").write_bytes(tape)
    save("record.json",dict(signature=hashlib.sha256(tape).hexdigest(),steps=1,routes=28,
                            dots=28,bad=0,jetons=2,decode_s=.0011))
    def family(widths,base,train,check):
        return dict(widths=widths,base="ref",options=dict(ref=dict(train=base,check=base),
                    trial=dict(train=train,check=check)))
    bank=dict(dot=family([2,4],[1,1],[.8,.9],[.85,.9]),
              down128=family([400,401],[0,0],[-.1,-.2],[.05,.15]))
    for f in ("latent_combine","mtp_concat","embed_streams"):
        bank[f]=family([1,2,3,4],[0]*4,[-.01]*4,[-.009]*4)
    save("bank.json",bank)


if __name__=="__main__":
    demo(Path(sys.argv[1]))
