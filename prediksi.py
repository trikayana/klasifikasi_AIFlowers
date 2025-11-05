from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# 1. Muat model yang sudah dilatih
model = load_model('model_bunga.h5')

# 2. Muat dan ubah ukuran gambar
img_path = 'anggrek.jpg'  # ubah sesuai nama file gambar kamu
img = image.load_img(img_path, target_size=(150, 150))  # ukuran harus sama dengan training

# 3. Konversi gambar ke array dan normalisasi
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# 4. Prediksi
prediksi = model.predict(img_array)
kelas = np.argmax(prediksi, axis=1)

# 5. Daftar nama kelas (sesuaikan dengan urutan folder dataset training kamu)
nama_kelas = ['Lilly', 'Lotus', 'Orchid','Sunflower','Tulip']

print("Prediksi model: ", nama_kelas[kelas[0]])

# 6. Tampilkan gambar yang diuji
plt.imshow(img)
plt.title(f"Prediksi: {nama_kelas[kelas[0]]}")
plt.axis('off')
plt.show()
