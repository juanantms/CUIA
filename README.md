# 🗺️ Asistente turístico de Granada · Computación Ubicua e Inteligencia Ambiental

**Grado en Ingeniería Informática · Universidad de Granada · Curso 2023**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

Proyecto final de la asignatura: un **asistente de turismo para Granada** que reconoce al usuario por su cara, identifica monumentos con la cámara, planifica rutas y se maneja por voz.

## ✨ Funcionalidades

- **👤 Reconocimiento facial:** identifica al usuario al entrar. Si no está registrado, le registra con su nombre y una foto, y estima su edad para adaptar las recomendaciones.
- **🏛️ Reconocimiento de monumentos en tiempo real:** compara cada imagen de la cámara con fotos de referencia usando **SIFT**. Reconoce la Alhambra, la Catedral, la Plaza de Toros y la Puerta de la Justicia. Diciendo "más información", la app reproduce por voz información sobre el monumento.
- **🧭 Rutas turísticas:** según la edad del usuario y su ubicación, propone una ruta y la dibuja en un **mapa interactivo**. Si llueve, recomienda quedarse en casa.
- **📍 Mapa en realidad aumentada:** superpone un mapa de Granada sobre marcadores **ArUco** repartidos por la ciudad.
- **🎙️ Control por voz:** comandos "ruta", "abrir mapa", "abrir cámara", "ayuda" y "salir", con respuestas habladas.

## 🛠️ Tecnologías

OpenCV (SIFT y ArUco) · face_recognition · DeepFace (estimación de edad) · MediaPipe · SpeechRecognition · gTTS · Folium

## 🚀 Ejecución

```bash
chmod +x instalacionLibrerias.sh
./instalacionLibrerias.sh
python3 main.py
```

Para probarlo sin estar registrado, se puede mostrar a la cámara una foto del usuario de ejemplo, y fotos de los monumentos para el reconocimiento.

📄 Detalles en la [memoria](Memoria.pdf) y en [InstruccionesUso](InstruccionesUso).

## 📁 Estructura

```
CUIA/
├── main.py         Programa principal
├── funciones.py    Reconocimiento, rutas, mapas y voz
├── cliente.py      Datos de los usuarios
├── img/            Fotos de referencia de los monumentos
├── datos/          Datos de los usuarios registrados (JSON)
└── registrados/    Fotos de los usuarios registrados
```
