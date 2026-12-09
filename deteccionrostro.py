import cv2

facecascade = cv2.CascadeClassifier('default.xml')
image2 = cv2.imread('2.jpg')
imageaux =image2.copy()
gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

faces2 = facecascade.detectMultiScale(gray2,1.1,5)
count = 0
for(x,y,w,h) in faces2:
    cv2.rectangle(image2,(x,y),(x+w,y+h),(0,255,0),2)
    rostro =imageaux[y:y+h,x:x+w]
    rostro = cv2.resize(rostro,(150,150),interpolation=cv2.INTER_CUBIC)
    cv2.imwrite('rostro_{}.jpg'.format(count),rostro)
    count = count + 1

    cv2.imshow('rostro',rostro)
    cv2.imshow('image2',image2)
    cv2.waitKey(0)
cv2.destroyAllWindows() 
