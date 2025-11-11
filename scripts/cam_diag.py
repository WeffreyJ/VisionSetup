import argparse, cv2, time

def main(idx, be):
    backend = dict(avfoundation=cv2.CAP_AVFOUNDATION, default=0).get(be, 0)
    cap = cv2.VideoCapture(idx, backend)
    print("opened:", cap.isOpened(), "index:", idx, "backend:", be)
    t=time.time(); n=0
    while True:
        ok, f = cap.read()
        if not ok: break
        n+=1
        if n%60==0:
            print("fps~", 60/(time.time()-t)); t=time.time()
        cv2.imshow("cam", f)
        if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); cv2.destroyAllWindows()


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--source",type=int,default=0)
    p.add_argument("--backend",choices=["avfoundation","default"],default="avfoundation")
    a=p.parse_args(); main(a.source,a.backend)
