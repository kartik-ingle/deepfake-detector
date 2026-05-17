import { useState } from "react"

function App() {

const [selectedImage, setSelectedImage] = useState(null)
const [preview, setPreview] = useState(null)
const [loading, setLoading] = useState(false)
const [result, setResult] = useState(null)

const handleImageChange = (e) => {


const file = e.target.files[0]

if (!file) return

setSelectedImage(file)

setPreview(URL.createObjectURL(file))

setResult(null)


}

const analyzeImage = async () => {


if (!selectedImage) return

setLoading(true)

const formData = new FormData()

formData.append("image", selectedImage)

try {

  const response = await fetch(
    "http://127.0.0.1:5000/predict",
    {
      method: "POST",
      body: formData,
    }
  )

  const data = await response.json()

  setResult(data)

} catch (error) {

  console.log(error)

}

setLoading(false)


}

return (


<div className="h-screen bg-black text-white px-6 py-6 overflow-hidden">

  <div className="max-w-7xl mx-auto">

    {/* Heading */}

    <div className="text-center mb-6">

      <h1 className="text-5xl font-extrabold bg-gradient-to-r from-purple-400 via-pink-500 to-red-500 bg-clip-text text-transparent">

        Deepfake Detector

      </h1>

      <p className="text-gray-400 mt-4 text-lg">

        AI-powered deepfake detection with explainable AI heatmaps

      </p>

    </div>

    {/* Main Grid */}

    <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">

      {/* LEFT SIDE */}

      <div className="bg-white/10 backdrop-blur-xl border border-white/10 rounded-3xl p-8 shadow-2xl h-[78vh]">

        <h2 className="text-3xl font-bold mb-6">

          Upload Image

        </h2>

        <label className="border-2 border-dashed border-gray-600 rounded-3xl h-72 flex flex-col items-center justify-center cursor-pointer hover:border-pink-500 transition-all duration-300 overflow-hidden">

          {

            preview ? (

              <img
                src={preview}
                alt="Preview"
                className="w-full h-full object-contain bg-black"
              />

            ) : (

              <div className="text-center">

                <p className="text-xl text-gray-300">

                  Click to Upload Image

                </p>

                <p className="text-sm text-gray-500 mt-2">

                  JPG, PNG supported

                </p>

              </div>

            )

          }

          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={handleImageChange}
          />

        </label>

        <button
          onClick={analyzeImage}
          disabled={!selectedImage || loading}
          className="w-full mt-8 py-4 rounded-2xl bg-gradient-to-r from-purple-500 via-pink-500 to-red-500 hover:scale-[1.02] transition-all duration-300 font-semibold text-lg disabled:opacity-50"
        >

          {

            loading
              ? "Analyzing Image..."
              : "Analyze Image"

          }

        </button>

      </div>

      {/* RIGHT SIDE */}

      <div className="bg-white/10 backdrop-blur-xl border border-white/10 rounded-3xl p-8 shadow-2xl h-[78vh]">

        <h2 className="text-3xl font-bold mb-6">

          Prediction Result

        </h2>

        {

          result ? (

            <div className="space-y-4 overflow-y-auto max-h-[65vh] pr-2">

              {/* Prediction */}

              <div className="flex items-center justify-between bg-black/30 rounded-2xl p-5 mb-5">

                <div>

                  <p className="text-gray-400 text-sm">

                    Prediction

                  </p>

                  <h3 className="text-3xl font-bold mt-1">

                    {result.prediction}

                  </h3>

                </div>

                <div className="px-5 py-2 rounded-full bg-gradient-to-r from-pink-500 to-red-500 text-white font-bold">

                  {result.confidence}%

                </div>

              </div>

              {/* Heatmap */}

              <div className="mb-6">

                <img
                  src={`${result.heatmap_path}?t=${new Date().getTime()}`}
                  alt="Heatmap"
                  className="w-full h-52 object-contain bg-black rounded-2xl border border-white/10"
                />

              </div>

              {/* Explanation */}

              <div className="bg-black/30 rounded-2xl p-5">

                <p className="text-gray-300 leading-7">

                  {result.explanation}

                </p>

              </div>

            </div>

          ) : (

            <div className="h-full flex items-center justify-center text-center text-gray-500">

              <div>

                <p className="text-2xl">

                  No Analysis Yet

                </p>

                <p className="mt-3">

                  Upload and analyze an image to view prediction results

                </p>

              </div>

            </div>

          )

        }

      </div>

    </div>

  </div>

</div>

)
}

export default App
