import math

from ultralytics  import  YOLO
import numpy as np
import  cv2

model=YOLO("./content/runs/detect/train/weights/best.pt")

img=cv2.imread("./images/image1.jpg")
img=cv2.resize(img,(600,650))

result=model(img)
r=result[0]

person_location=[]
forklift_location=[]

for box in r.boxes:


    sinif=box.cls[0].numpy()
    sinif=r.names[int(sinif)]



    x1,y1,x2,y2=list(map(int,box.xyxy[0]))
    x_ort=int(np.mean([x1,x2]))
    y_ort=int(np.mean([y1,y2]))

    if sinif == "person":
        person_location.append((x_ort,y_ort))
    else:
        forklift_location.append((x_ort,y_ort))

    dogruluk=box.conf[0].numpy()
    text=f"c: {sinif} a: {dogruluk:.2f}"
    cv2.putText(img,text,(x1-10,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,100,100),1)
    cv2.rectangle(img,(x1,y1),(x2,y2),(120,120,7),3)


tehlike_esiği=300
for item in forklift_location:
    x2,y2=item
    for person in person_location:
        x1,y1=person
        cizgi_orta_x=int((x1+x2)/2)
        cizgi_orta_y=int((y1+y2)/2)
        distance=math.dist(item,person)
        text=f"mesafe : {round(distance,2)}"

        if distance < tehlike_esiği:
            line_color=(0,0,255)
            line_thickness=4
        else:
            line_color=(0,255,0)
            line_thickness=1

        cv2.line(img,person,item,line_color,line_thickness)
        cv2.putText(img,text,(cizgi_orta_x,cizgi_orta_y),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)




cv2.imshow("images",img)
cv2.waitKey(0)








