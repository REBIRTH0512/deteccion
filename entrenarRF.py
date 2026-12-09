import cv2
import os
import numpy as np

datapath = "C:/Users/Issac/OneDrive/Documentos/deteccionrostros/datos"
peapoleList = os.listdir(datapath)
print("Lista de personas: ", peapoleList)

labels = []
facesData = []
label = 0

for nameDir in peapoleList:
    personPath = datapath + "/" + nameDir
    print("Leyendo las imágenes")

    for fileName in os.listdir(personPath):
        print("Rostro: ", nameDir + "/" + fileName)
        labels.append(label)
        facesData.append(cv2.imread(personPath + "/" + fileName, 0))
        image = cv2.imread(personPath + "/" + fileName, 0) 
    label += 1

#print("labels= ", labels)
#print("Número de etiquetas 0: ", np.count_nonzero(np.array(labels) == 0))
#print("Número de etiquetas 1: ", np.count_nonzero(np.array(labels) == 1))
#print("Número de etiquetas 2: ", np.count_nonzero(np.array(labels) == 2))

face_recog = cv2.face.EigenFaceRecognizer_create()
print("Entrenando...")
face_recog.train(facesData, np.array(labels))

face_recog.write("modeloEigenFace.xml")
print("Modelo almacenado...")
