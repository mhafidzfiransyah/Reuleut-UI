import cv2, numpy as np, os
for n in sorted(os.listdir("eval")):
    d=os.path.join("eval",n)
    if not os.path.isdir(d) or not os.path.exists(d+"/recon.png"): continue
    a=cv2.imread(d+"/input_resized.png"); b=cv2.imread(d+"/recon.png")
    cv2.imwrite(d+"/compare.png", np.hstack([a,b]))
    print(d)

