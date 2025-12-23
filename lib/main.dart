import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'dart:convert';
import 'dart:typed_data';

void main() {
  runApp(const PlantDiseaseApp());
}

class PlantDiseaseApp extends StatelessWidget {
  const PlantDiseaseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Plant Disease Detection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.green,
          brightness: Brightness.light,
        ),
        useMaterial3: true,
        cardTheme: CardThemeData(
          elevation: 2,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
        ),
      ),
      home: const PlantDiseaseDetector(),
    );
  }
}

class PlantDiseaseDetector extends StatefulWidget {
  const PlantDiseaseDetector({super.key});

  @override
  State<PlantDiseaseDetector> createState() => _PlantDiseaseDetectorState();
}

class _PlantDiseaseDetectorState extends State<PlantDiseaseDetector> {
  // TFLite Model
  Interpreter? _interpreter;
  List<String>? _labels;
  Map<String, dynamic>? _remedies;

  // UI State
  File? _selectedImage;
  bool _isLoading = false;
  PredictionResult? _predictionResult;

  // Image Picker
  final ImagePicker _picker = ImagePicker();

  // Model Configuration
  static const int inputSize = 224;
  static const double confidenceThreshold = 0.6;
  static const double entropyThreshold = 2.5;
  static const double top2RatioThreshold = 2.0;

  @override
  void initState() {
    super.initState();
    _loadModel();
    _loadLabels();
    _loadRemedies();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  // ==================== MODEL LOADING ====================

  Future<void> _loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset(
        'assets/models/model_FLOAT32.tflite',
        options: InterpreterOptions()..threads = 4,
      );

      // Debug: Print model input/output details
      print('✅ Model loaded successfully');
      print('Input tensor: ${_interpreter!.getInputTensor(0).shape}');
      print('Input type: ${_interpreter!.getInputTensor(0).type}');
      print('Output tensor: ${_interpreter!.getOutputTensor(0).shape}');
      print('Output type: ${_interpreter!.getOutputTensor(0).type}');
    } catch (e) {
      print('❌ Error loading model: $e');
    }
  }

  Future<void> _loadLabels() async {
    try {
      final jsonString = await rootBundle.loadString(
        'assets/data/class_mappings.json',
      );
      final jsonData = json.decode(jsonString);
      _labels = List<String>.from(jsonData['class_names']);
      print('✅ Labels loaded: ${_labels?.length} classes');
    } catch (e) {
      print('❌ Error loading labels: $e');
    }
  }

  Future<void> _loadRemedies() async {
    try {
      final jsonString = await rootBundle.loadString(
        'assets/data/remedies.json',
      );
      _remedies = json.decode(jsonString);
      print('✅ Remedies loaded');
    } catch (e) {
      print('❌ Error loading remedies: $e');
    }
  }

  // ==================== IMAGE PROCESSING ====================

  Future<Float32List> _preprocessImage(File imageFile) async {
    // Read image
    final bytes = await imageFile.readAsBytes();
    img.Image? image = img.decodeImage(bytes);

    if (image == null) throw Exception('Failed to decode image');

    // Resize to 224x224
    img.Image resizedImage = img.copyResize(
      image,
      width: inputSize,
      height: inputSize,
      interpolation: img.Interpolation.linear,
    );

    // Create Float32List for input [1 * 224 * 224 * 3]
    var inputBytes = Float32List(1 * inputSize * inputSize * 3);
    int pixelIndex = 0;

    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = resizedImage.getPixel(x, y);

        // Standard Float32 conversion.
        // We pass the RAW RGB values (0-255).
        // EfficientNet has internal layers to handle normalization.
        inputBytes[pixelIndex++] = pixel.r.toDouble();
        inputBytes[pixelIndex++] = pixel.g.toDouble();
        inputBytes[pixelIndex++] = pixel.b.toDouble();
      }
    }

    return inputBytes;
  }
  // ==================== PREDICTION ====================

  double _calculateEntropy(List<double> probabilities) {
    double entropy = 0.0;
    for (var p in probabilities) {
      if (p > 0) {
        entropy -= p * math.log(p);
      }
    }
    return entropy;
  }

  Future<PredictionResult> _predict(File imageFile) async {
    if (_interpreter == null || _labels == null) {
      throw Exception('Model or labels not loaded');
    }

    try {
      // 1. Preprocess image (Returns Float32List with 0-255 values)
      final inputBytes = await _preprocessImage(imageFile);

      // 2. Reshape input to [1, 224, 224, 3]
      // Uses the ReshapeExtension defined at the bottom of the file
      final input = inputBytes.reshape([1, inputSize, inputSize, 3]);

      // 3. Prepare output buffer
      // The Float32 model outputs probabilities directly, so we use Float32List
      var output = Float32List(1 * _labels!.length).reshape([1, _labels!.length]);

      // 4. Run inference
      _interpreter!.run(input, output);

      // 5. Get probabilities
      // Since this is a standard Float32 model, we read the values directly.
      List<double> probabilities = [];
      for (int i = 0; i < _labels!.length; i++) {
        probabilities.add(output[0][i]);
      }

      // 6. Map to labels and sort
      List<Prediction> predictions = [];
      for (int i = 0; i < probabilities.length; i++) {
        predictions.add(Prediction(
          className: _labels![i],
          confidence: probabilities[i],
        ));
      }

      // Sort: Highest confidence first
      predictions.sort((a, b) => b.confidence.compareTo(a.confidence));

      // 7. Calculate metrics for out-of-scope detection
      double topConfidence = predictions[0].confidence;
      double secondConfidence = predictions[1].confidence;
      double entropy = _calculateEntropy(probabilities);
      double top2Ratio = topConfidence / (secondConfidence + 1e-10);

      // 8. Determine if Out-of-Scope
      List<String> rejectionReasons = [];
      if (topConfidence < confidenceThreshold) {
        rejectionReasons.add('Low confidence (${(topConfidence * 100).toStringAsFixed(1)}%)');
      }
      if (entropy > entropyThreshold) {
        rejectionReasons.add('High uncertainty');
      }
      if (top2Ratio < top2RatioThreshold) {
        rejectionReasons.add('Ambiguous prediction');
      }

      bool isOutOfScope = rejectionReasons.isNotEmpty;

      // 9. Get Remedies (if in scope)
      List<String>? remedies;
      bool isHealthy = false;

      if (!isOutOfScope) {
        final parsedClass = _parseClassName(predictions[0].className);
        isHealthy = (parsedClass['disease'] ?? '').toLowerCase().contains('healthy');
        remedies = _getRemedies(
          parsedClass['plant'] ?? '',
          parsedClass['disease'] ?? '',
        );
      }

      return PredictionResult(
        topPredictions: predictions.take(3).toList(),
        isOutOfScope: isOutOfScope,
        rejectionReasons: rejectionReasons,
        entropy: entropy,
        top2Ratio: top2Ratio,
        remedies: remedies,
        isHealthy: isHealthy,
      );

    } catch (e) {
      print('❌ Prediction error: $e');
      print('❌ Stack trace: ${StackTrace.current}');
      rethrow;
    }
  }

  // Add this helper function inside your class
  List<double> _softmax(List<double> logits) {
    double maxLogit = logits.reduce(math.max);
    List<double> exps = logits.map((e) => math.exp(e - maxLogit)).toList();
    double sumExps = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sumExps).toList();
  }

  // ==================== HELPER FUNCTIONS ====================

  Map<String, String> _parseClassName(String className) {
    // Parse "Rose_Yellow_Mosaic_Virus" -> Plant: "Rose", Disease: "Yellow Mosaic Virus"
    List<String> parts = className.split('_');
    String plant = parts[0];
    String disease = parts.sublist(1).join(' ');

    return {
      'plant': plant,
      'disease': disease,
    };
  }

  List<String>? _getRemedies(String plant, String disease) {
    if (_remedies == null) return null;

    // Handle "Money Plant" as special case
    String plantKey = plant;
    if (plant == 'Money') plantKey = 'Money Plant';

    if (_remedies!.containsKey(plantKey)) {
      final plantRemedies = _remedies![plantKey] as Map<String, dynamic>;

      // Try exact match first
      if (plantRemedies.containsKey(disease)) {
        return List<String>.from(plantRemedies[disease]);
      }

      // Try partial match (case insensitive)
      for (var key in plantRemedies.keys) {
        if (key.toLowerCase().contains(disease.toLowerCase()) ||
            disease.toLowerCase().contains(key.toLowerCase())) {
          return List<String>.from(plantRemedies[key]);
        }
      }
    }

    return null;
  }

  List<String> _getGeneralCareTips(String plant) {
    // General care tips for healthy plants
    Map<String, List<String>> careTips = {
      'Rose': [
        'Water regularly, keeping soil moist but not waterlogged',
        'Provide 6+ hours of sunlight daily',
        'Fertilize every 2-3 weeks during growing season',
        'Prune dead flowers to encourage new blooms',
        'Ensure good air circulation around plant',
      ],
      'Hibiscus': [
        'Water when top inch of soil is dry',
        'Provide bright indirect light',
        'Maintain humidity around 50-60%',
        'Fertilize monthly during growing season',
        'Prune to maintain shape and size',
      ],
      'Money Plant': [
        'Water when soil surface is dry',
        'Thrives in low to bright indirect light',
        'Clean leaves regularly to remove dust',
        'Fertilize every 2-3 months',
        'Prune to encourage bushier growth',
      ],
      'Chrysanthemum': [
        'Keep soil consistently moist',
        'Provide bright indirect light',
        'Pinch back stems for bushier growth',
        'Fertilize every 2 weeks during blooming',
        'Maintain cool temperatures (60-70°F)',
      ],
      'Turmeric': [
        'Water regularly to keep soil moist',
        'Provide partial shade to full sun',
        'Use well-draining, rich soil',
        'Harvest rhizomes 7-10 months after planting',
        'Maintain warm temperatures (68-86°F)',
      ],
    };

    return careTips[plant] ?? [
      'Provide appropriate lighting for your plant',
      'Water when soil is dry',
      'Ensure good drainage',
      'Fertilize during growing season',
      'Monitor for pests regularly',
    ];
  }

  // ==================== UI ACTIONS ====================

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? pickedFile = await _picker.pickImage(
        source: source,
        maxWidth: 1920,
        maxHeight: 1920,
        imageQuality: 85,
      );

      if (pickedFile != null) {
        setState(() {
          _selectedImage = File(pickedFile.path);
          _predictionResult = null;
          _isLoading = true;
        });

        // Run prediction
        try {
          final result = await _predict(_selectedImage!);
          setState(() {
            _predictionResult = result;
            _isLoading = false;
          });
        } catch (e) {
          setState(() => _isLoading = false);
          print('❌ Prediction failed: $e');
          _showError('Prediction failed: ${e.toString()}');
        }
      }
    } catch (e) {
      setState(() => _isLoading = false);
      print('❌ Image picker error: $e');
      _showError('Error picking image: ${e.toString()}');
    }
  }

  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: Colors.red,
      ),
    );
  }

  // ==================== UI BUILD ====================

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.grey[50],
      appBar: AppBar(
        title: const Text(
          '🌿 Plant Disease Detection',
          style: TextStyle(fontWeight: FontWeight.bold),
        ),
        centerTitle: true,
        elevation: 0,
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Image Selection Card
              _buildImageSelectionCard(),

              const SizedBox(height: 16),

              // Display selected image
              if (_selectedImage != null) _buildImagePreview(),

              const SizedBox(height: 16),

              // Loading indicator
              if (_isLoading) _buildLoadingIndicator(),

              // Prediction results
              if (_predictionResult != null && !_isLoading)
                _buildPredictionResults(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildImageSelectionCard() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          children: [
            const Icon(
              Icons.image_outlined,
              size: 64,
              color: Colors.green,
            ),
            const SizedBox(height: 16),
            const Text(
              'Select Plant Leaf Image',
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 8),
            const Text(
              'Take a photo or choose from gallery',
              style: TextStyle(color: Colors.grey),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 20),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Camera'),
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 16),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.tonalIcon(
                    onPressed: () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Gallery'),
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 16),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildImagePreview() {
    return Card(
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Image.file(
            _selectedImage!,
            height: 300,
            width: double.infinity,
            fit: BoxFit.cover,
          ),
          Padding(
            padding: const EdgeInsets.all(12.0),
            child: Row(
              children: [
                const Icon(Icons.check_circle, color: Colors.green, size: 20),
                const SizedBox(width: 8),
                const Text(
                  'Image selected',
                  style: TextStyle(fontWeight: FontWeight.w500),
                ),
                const Spacer(),
                TextButton.icon(
                  onPressed: () {
                    setState(() {
                      _selectedImage = null;
                      _predictionResult = null;
                    });
                  },
                  icon: const Icon(Icons.close),
                  label: const Text('Clear'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLoadingIndicator() {
    return const Card(
      child: Padding(
        padding: EdgeInsets.all(32.0),
        child: Column(
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 16),
            Text(
              'Analyzing plant...',
              style: TextStyle(fontSize: 16),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildPredictionResults() {
    if (_predictionResult == null) return const SizedBox.shrink();

    if (_predictionResult!.isOutOfScope) {
      return _buildOutOfScopeCard();
    } else {
      return Column(
        children: [
          _buildPredictionCard(),
          const SizedBox(height: 16),
          _buildRemediesCard(),
        ],
      );
    }
  }

  Widget _buildOutOfScopeCard() {
    return Card(
      color: Colors.orange[50],
      child: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          children: [
            const Icon(
              Icons.warning_amber_rounded,
              size: 64,
              color: Colors.orange,
            ),
            const SizedBox(height: 16),
            const Text(
              'Unable to Classify',
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 8),
            const Text(
              'This image doesn\'t match any known plant disease',
              textAlign: TextAlign.center,
              style: TextStyle(color: Colors.black87),
            ),
            const SizedBox(height: 16),
            const Divider(),
            const SizedBox(height: 8),
            const Align(
              alignment: Alignment.centerLeft,
              child: Text(
                'Possible reasons:',
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
            ),
            const SizedBox(height: 8),
            ...(_predictionResult!.rejectionReasons.map((reason) => Padding(
              padding: const EdgeInsets.symmetric(vertical: 4.0),
              child: Row(
                children: [
                  const Icon(Icons.circle, size: 6, color: Colors.orange),
                  const SizedBox(width: 8),
                  Expanded(child: Text(reason)),
                ],
              ),
            ))),
            const SizedBox(height: 16),
            const Divider(),
            const SizedBox(height: 8),
            const Text(
              'Top predictions (if forced):',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            ...(_predictionResult!.topPredictions.map((pred) {
              final parsed = _parseClassName(pred.className);
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 4.0),
                child: Row(
                  children: [
                    Expanded(
                      child: Text(
                        '${parsed['plant']} - ${parsed['disease']}',
                        style: const TextStyle(fontSize: 12),
                      ),
                    ),
                    Text(
                      '${(pred.confidence * 100).toStringAsFixed(1)}%',
                      style: const TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ],
                ),
              );
            })),
          ],
        ),
      ),
    );
  }

  Widget _buildPredictionCard() {
    final topPred = _predictionResult!.topPredictions[0];
    final parsed = _parseClassName(topPred.className);

    return Card(
      color: _predictionResult!.isHealthy ? Colors.green[50] : Colors.blue[50],
      child: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          children: [
            Icon(
              _predictionResult!.isHealthy
                  ? Icons.check_circle_outline
                  : Icons.medical_services_outlined,
              size: 64,
              color: _predictionResult!.isHealthy ? Colors.green : Colors.blue,
            ),
            const SizedBox(height: 16),
            Text(
              _predictionResult!.isHealthy ? 'Plant is Healthy!' : 'Disease Detected',
              style: const TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(12),
              ),
              child: Column(
                children: [
                  Row(
                    children: [
                      const Icon(Icons.eco, color: Colors.green),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          parsed['plant']!,
                          style: const TextStyle(
                            fontSize: 18,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Icon(
                        _predictionResult!.isHealthy
                            ? Icons.favorite
                            : Icons.coronavirus,
                        color: _predictionResult!.isHealthy
                            ? Colors.green
                            : Colors.red,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          parsed['disease']!,
                          style: const TextStyle(fontSize: 16),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            _buildConfidenceBar(topPred.confidence),
            const SizedBox(height: 16),
            const Divider(),
            const SizedBox(height: 8),
            const Text(
              'Top 3 Predictions:',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            ...(_predictionResult!.topPredictions.asMap().entries.map((entry) {
              final idx = entry.key;
              final pred = entry.value;
              final parsed = _parseClassName(pred.className);
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 4.0),
                child: Row(
                  children: [
                    Text(
                      '${idx + 1}.',
                      style: const TextStyle(fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '${parsed['disease']}',
                        style: const TextStyle(fontSize: 13),
                      ),
                    ),
                    Text(
                      '${(pred.confidence * 100).toStringAsFixed(1)}%',
                      style: const TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ],
                ),
              );
            })),
          ],
        ),
      ),
    );
  }

  Widget _buildConfidenceBar(double confidence) {
    Color barColor;
    if (confidence > 0.9) {
      barColor = Colors.green;
    } else if (confidence > 0.7) {
      barColor = Colors.orange;
    } else {
      barColor = Colors.red;
    }

    return Column(
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            const Text(
              'Confidence',
              style: TextStyle(fontWeight: FontWeight.w500),
            ),
            Text(
              '${(confidence * 100).toStringAsFixed(1)}%',
              style: const TextStyle(
                fontWeight: FontWeight.bold,
                fontSize: 16,
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(8),
          child: LinearProgressIndicator(
            value: confidence,
            minHeight: 12,
            backgroundColor: Colors.grey[300],
            valueColor: AlwaysStoppedAnimation<Color>(barColor),
          ),
        ),
      ],
    );
  }

  Widget _buildRemediesCard() {
    final topPred = _predictionResult!.topPredictions[0];
    final parsed = _parseClassName(topPred.className);

    List<String> remedies;
    String title;
    Color cardColor;
    IconData icon;

    if (_predictionResult!.isHealthy) {
      title = 'General Care Tips';
      remedies = _getGeneralCareTips(parsed['plant']!);
      cardColor = Colors.green[50]!;
      icon = Icons.tips_and_updates;
    } else {
      title = 'Recommended Treatment';
      remedies = _predictionResult!.remedies ??
          ['No specific remedies available for this disease'];
      cardColor = Colors.purple[50]!;
      icon = Icons.local_hospital;
    }

    return Card(
      color: cardColor,
      child: Padding(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(icon, color: Colors.purple),
                const SizedBox(width: 8),
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
            if (_predictionResult!.isHealthy) ...[
              const SizedBox(height: 8),
              Text(
                'Your ${parsed['plant']} is healthy! Here are some general care tips:',
                style: TextStyle(
                  color: Colors.grey[700],
                  fontSize: 13,
                ),
              ),
            ],
            const SizedBox(height: 16),
            ...remedies.asMap().entries.map((entry) {
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 6.0),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Container(
                      margin: const EdgeInsets.only(top: 4),
                      width: 24,
                      height: 24,
                      decoration: BoxDecoration(
                        color: Colors.purple,
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: Center(
                        child: Text(
                          '${entry.key + 1}',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        entry.value,
                        style: const TextStyle(fontSize: 14, height: 1.5),
                      ),
                    ),
                  ],
                ),
              );
            }),
          ],
        ),
      ),
    );
  }
}

// ==================== DATA MODELS ====================

class Prediction {
  final String className;
  final double confidence;

  Prediction({
    required this.className,
    required this.confidence,
  });
}

class PredictionResult {
  final List<Prediction> topPredictions;
  final bool isOutOfScope;
  final List<String> rejectionReasons;
  final double entropy;
  final double top2Ratio;
  final List<String>? remedies;
  final bool isHealthy;

  PredictionResult({
    required this.topPredictions,
    required this.isOutOfScope,
    required this.rejectionReasons,
    required this.entropy,
    required this.top2Ratio,
    this.remedies,
    required this.isHealthy,
  });
}

// Extension to reshape Float32List
extension ReshapeExtension on Float32List {
  List reshape(List<int> shape) {
    if (shape.length == 2) {
      return List.generate(
        shape[0],
            (i) => sublist(i * shape[1], (i + 1) * shape[1]),
      );
    } else if (shape.length == 4) {
      // For input: [batch, height, width, channels]
      var result = <List<List<List<double>>>>[];
      int batch = shape[0];
      int height = shape[1];
      int width = shape[2];
      int channels = shape[3];

      for (int b = 0; b < batch; b++) {
        var batchData = <List<List<double>>>[];
        for (int h = 0; h < height; h++) {
          var rowData = <List<double>>[];
          for (int w = 0; w < width; w++) {
            var pixelData = <double>[];
            for (int c = 0; c < channels; c++) {
              int index = b * height * width * channels +
                  h * width * channels +
                  w * channels +
                  c;
              pixelData.add(this[index]);
            }
            rowData.add(pixelData);
          }
          batchData.add(rowData);
        }
        result.add(batchData);
      }
      return result;
    }
    return this;
  }
}