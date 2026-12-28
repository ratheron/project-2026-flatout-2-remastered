import json
from pathlib import Path
B=Path.home()/"fo2work/gen"; L={e["hash"]:e for e in json.loads((B/"all/items.json").read_text())}
line="The painted line on the road. Twice the size, real paint on asphalt grain, clean edges."
N={"CE8C60BC4EB0":"It is a lamp: two pairs of round floodlights near the top and a small box light below. Wall from SDXL, lamps cleaned up.","45AB5F41D99F":"Same lamps as in the canal version.",
"4F507381DCCA":"SDXL look, green stuff removed, signs readable.","560013B03720":"New: smooth and close to the original. Other version: SDXL body with the drawn face kept.",
"4E6CBCAC9FF5":"What it is: the tyre barriers beside the arena tracks. Strips of tyre tread painted with arrows, plus the curved tops of the tyres.",
"C82F6C936A4C":"The yellow strip on the road. "+line.split(". ")[1],"24FA34E2C0B4":"The white strip on the road. "+line.split(". ")[1],
**{h:line for h in ("69FD8EEDC02A","21FB1B700AC2","9B57171148C4","5510A7C7C75A","66060BE5328C","64EECDF83B26")},
**{h:"Holes in the metal redrawn round and sharp, four times the original size." for h in ("616FF981C810","AC2537B6C51C","BD42D7F0B4D6")},
"BABE22B7E1D0":"SDXL wall, clean fan.",**{h:"Real blades of grass. New: short lawn. Other version: longer grass lying in one direction. It is grey on purpose, the game colours it green." for h in ("FD8787BA184F","A52C68FEE661","4F19E40BE20A")},
"E087E9B78B9C":"SDXL branches with the white blossoms back. Two versions.","AC93548D498C":"Bush redone with its blossoms. Two versions.",
"F2BCA34256D3":"Clean plastic, straight stripes, nothing added.","A8D5F2472137":"Clean plastic, straight stripes, nothing added.",
"E7D2E58F938E":"More detailed plastic seats.","080EC0BC4E26":"Plastic instead of wood.","E6CD20DC459E":"Plastic, same as the others.","AE834DD7B758":"Plastic, same as the others.",
**{h:"Clean paint, sharp numbers, no blobs." for h in ("78E62A579B7D","41FDD0164110")},"9A28BA97E654":"Clean sheet, sharp numbers.",
"92600561480F":"SDXL surface, all letters checked.",**{h:"SDXL wall, with the ornaments in the upper part back." for h in ("C4AEB675F86F","688DB9D01772","A97DC06EFD4E","34A4C85A2A35")},
**{h:"SDXL look with the correct text." for h in ("8979B5A0644D","ECE08A22A30F","E1474E3AAE33","B4F07E62F8F6","A53A14F073A4","7B93DFDA930B","4166CF5B5A39","713DD4D23CAA","40B4328FCB4D","EB3C51BB7434")},
"C74331269C3F":"SDXL wood, the lower part is a smooth concrete floor now.","2FC117C62574":"SDXL pipes, screw repaired.","6A0BAC32BB71":"SDXL planter with real plants.","1FAFE5227D0C":"SDXL look, red and green lamps repaired.",
"FBF850C661A5":"Pine bark, made new.","C4A70EA9282D":"Redrawn: straight frames and clean glass.","9FFE17210BEF":"Redrawn as a real tunnel lamp: metal frame, frosted cover, two tubes.","4DA167B325BC":"SDXL look, door handle repaired.",
"C493FCF1CB8C":"What it is: the steel of the rails themselves, not the gravel. Dark worn metal.","CA09834A9C7C":"Smooth housing. New: green, yellow and red lamps clearly visible. Other version: lamps switched off, as in the original.","6B3FF7236AB2":"No new version. This one was not checked in your last round."}
order=list(json.loads((B/"picks-2.json").read_text(encoding="utf-8")).keys()) if (B/"picks-2.json").exists() else []
bad=[h for h in N if h not in L]; print("unknown",bad); N=dict(sorted(N.items(),key=lambda k: order.index(k[0]) if k[0] in order else 9999))
W=B/"all/rework"; print("without new file",[(h,L[h]["name"]) for h in N if not (W/f"{h}_a.png").exists()])
for h in N: print(h,L[h]["name"],L[h]["area"],"b" if (W/f"{h}_b.png").exists() else "")
(B/"rework.json").write_text(json.dumps({h:{"note":t} for h,t in N.items()},indent=1)); print(len(N))
