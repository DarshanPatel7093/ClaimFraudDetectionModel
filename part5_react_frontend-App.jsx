import React, { useState } from 'react';
import { Upload, FileText, CheckCircle, XCircle, AlertCircle, Activity, DollarSign, Calendar, User } from 'lucide-react';

const API_BASE_URL = 'http://localhost:5000/api';

const MedicalFraudDetectionApp = () => {
    const [activeTab, setActiveTab] = useState('upload');
    const [file, setFile] = useState(null);
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState(null);
    const [error, setError] = useState(null);

    // Manual entry state
    const [manualData, setManualData] = useState({
        patient_id: '',
        age: '',
        gender: 'Male',
        diagnosis: '',
        severity: 'low',
        admit_date: '',
        discharge_date: '',
        duration_days: '',
        medicines: '',
        medicines_cost: '',
        tests: '',
        tests_cost: '',
        procedures: '',
        procedures_cost: '',
        total_amount: ''
    });

    const handleFileChange = (e) => {
        const selectedFile = e.target.files[0];
        if (selectedFile) {
            const validTypes = ['application/pdf', 'image/png', 'image/jpeg', 'image/jpg'];
            if (validTypes.includes(selectedFile.type)) {
                setFile(selectedFile);
                setError(null);
            } else {
                setError('Please upload a PDF or image file (PNG, JPG, JPEG)');
                setFile(null);
            }
        }
    };

    const handleUpload = async () => {
        if (!file) {
            setError('Please select a file first');
            return;
        }

        setLoading(true);
        setError(null);
        setResult(null);

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch(`${API_BASE_URL}/upload`, {
                method: 'POST',
                body: formData,
            });

            const data = await response.json();

            if (data.success) {
                setResult(data);
            } else {
                setError(data.error || 'Failed to process bill');
            }
        } catch (err) {
            setError('Failed to connect to server. Make sure the API is running on port 5000.');
        } finally {
            setLoading(false);
        }
    };

    const handleManualSubmit = async () => {
        setLoading(true);
        setError(null);
        setResult(null);

        // Convert string numbers to actual numbers
        const processedData = {
            ...manualData,
            age: parseInt(manualData.age) || 0,
            duration_days: parseInt(manualData.duration_days) || 1,
            medicines_cost: parseFloat(manualData.medicines_cost) || 0,
            tests_cost: parseFloat(manualData.tests_cost) || 0,
            procedures_cost: parseFloat(manualData.procedures_cost) || 0,
            total_amount: parseFloat(manualData.total_amount) || 0,
        };

        try {
            const response = await fetch(`${API_BASE_URL}/validate`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(processedData),
            });

            const data = await response.json();

            if (data.success) {
                setResult(data);
            } else {
                setError(data.error || 'Validation failed');
            }
        } catch (err) {
            setError('Failed to connect to server. Make sure the API is running on port 5000.');
        } finally {
            setLoading(false);
        }
    };

    const handleManualChange = (e) => {
        const { name, value } = e.target;
        setManualData(prev => ({ ...prev, [name]: value }));
    };

    const StatusBadge = ({ status }) => {
        const getStatusConfig = () => {
            switch (status) {
                case 'APPROVED':
                    return { icon: CheckCircle, color: 'bg-green-100 text-green-800 border-green-300', text: 'Approved' };
                case 'REJECTED':
                    return { icon: XCircle, color: 'bg-red-100 text-red-800 border-red-300', text: 'Rejected' };
                case 'PENDING':
                    return { icon: AlertCircle, color: 'bg-yellow-100 text-yellow-800 border-yellow-300', text: 'Pending' };
                default:
                    return { icon: AlertCircle, color: 'bg-gray-100 text-gray-800 border-gray-300', text: status };
            }
        };

        const config = getStatusConfig();
        const Icon = config.icon;

        return (
            <div className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg border-2 font-semibold ${config.color}`}>
                <Icon className="w-5 h-5" />
                {config.text}
            </div>
        );
    };

    return (
        <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
            {/* Header */}
            <header className="bg-white shadow-md">
                <div className="max-w-7xl mx-auto px-4 py-6">
                    <div className="flex items-center gap-3">
                        <Activity className="w-8 h-8 text-indigo-600" />
                        <div>
                            <h1 className="text-3xl font-bold text-gray-900">Medical Bill Fraud Detection</h1>
                            <p className="text-sm text-gray-600">AI-Powered Insurance Claim Validation</p>
                        </div>
                    </div>
                </div>
            </header>

            {/* Main Content */}
            <main className="max-w-7xl mx-auto px-4 py-8">
                {/* Tabs */}
                <div className="bg-white rounded-lg shadow-md mb-6">
                    <div className="flex border-b">
                        <button
                            onClick={() => setActiveTab('upload')}
                            className={`flex-1 px-6 py-4 font-semibold transition-colors ${activeTab === 'upload'
                                    ? 'text-indigo-600 border-b-2 border-indigo-600 bg-indigo-50'
                                    : 'text-gray-600 hover:bg-gray-50'
                                }`}
                        >
                            <Upload className="w-5 h-5 inline mr-2" />
                            Upload Bill
                        </button>
                        <button
                            onClick={() => setActiveTab('manual')}
                            className={`flex-1 px-6 py-4 font-semibold transition-colors ${activeTab === 'manual'
                                    ? 'text-indigo-600 border-b-2 border-indigo-600 bg-indigo-50'
                                    : 'text-gray-600 hover:bg-gray-50'
                                }`}
                        >
                            <FileText className="w-5 h-5 inline mr-2" />
                            Manual Entry
                        </button>
                    </div>

                    {/* Upload Tab */}
                    {activeTab === 'upload' && (
                        <div className="p-8">
                            <div className="border-2 border-dashed border-gray-300 rounded-lg p-12 text-center hover:border-indigo-400 transition-colors">
                                <Upload className="w-16 h-16 mx-auto text-gray-400 mb-4" />
                                <input
                                    type="file"
                                    id="file-upload"
                                    className="hidden"
                                    accept=".pdf,.png,.jpg,.jpeg"
                                    onChange={handleFileChange}
                                />
                                <label
                                    htmlFor="file-upload"
                                    className="cursor-pointer text-indigo-600 hover:text-indigo-700 font-semibold"
                                >
                                    Choose a file
                                </label>
                                <span className="text-gray-600"> or drag and drop</span>
                                <p className="text-sm text-gray-500 mt-2">PDF, PNG, JPG up to 16MB</p>

                                {file && (
                                    <div className="mt-4 p-4 bg-indigo-50 rounded-lg inline-block">
                                        <FileText className="w-5 h-5 inline text-indigo-600 mr-2" />
                                        <span className="text-sm font-medium text-indigo-900">{file.name}</span>
                                    </div>
                                )}
                            </div>

                            <button
                                onClick={handleUpload}
                                disabled={!file || loading}
                                className="w-full mt-6 bg-indigo-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-indigo-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors"
                            >
                                {loading ? 'Processing...' : 'Analyze Bill'}
                            </button>
                        </div>
                    )}

                    {/* Manual Entry Tab */}
                    {activeTab === 'manual' && (
                        <div className="p-8">
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Patient ID</label>
                                    <input
                                        type="text"
                                        name="patient_id"
                                        value={manualData.patient_id}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="PAT001"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Age</label>
                                    <input
                                        type="number"
                                        name="age"
                                        value={manualData.age}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="45"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Gender</label>
                                    <select
                                        name="gender"
                                        value={manualData.gender}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                    >
                                        <option value="Male">Male</option>
                                        <option value="Female">Female</option>
                                        <option value="Unknown">Unknown</option>
                                    </select>
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Diagnosis</label>
                                    <input
                                        type="text"
                                        name="diagnosis"
                                        value={manualData.diagnosis}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="diabetes, fever, etc."
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Severity</label>
                                    <select
                                        name="severity"
                                        value={manualData.severity}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                    >
                                        <option value="low">Low</option>
                                        <option value="medium">Medium</option>
                                        <option value="high">High</option>
                                    </select>
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Duration (days)</label>
                                    <input
                                        type="number"
                                        name="duration_days"
                                        value={manualData.duration_days}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="3"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Admit Date</label>
                                    <input
                                        type="date"
                                        name="admit_date"
                                        value={manualData.admit_date}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Discharge Date</label>
                                    <input
                                        type="date"
                                        name="discharge_date"
                                        value={manualData.discharge_date}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                    />
                                </div>

                                <div className="md:col-span-2">
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Medicines (comma separated)</label>
                                    <input
                                        type="text"
                                        name="medicines"
                                        value={manualData.medicines}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="paracetamol, ibuprofen"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Medicines Cost (₹)</label>
                                    <input
                                        type="number"
                                        name="medicines_cost"
                                        value={manualData.medicines_cost}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="500"
                                    />
                                </div>

                                <div className="md:col-span-2">
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Tests (comma separated)</label>
                                    <input
                                        type="text"
                                        name="tests"
                                        value={manualData.tests}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="blood_test, xray"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Tests Cost (₹)</label>
                                    <input
                                        type="number"
                                        name="tests_cost"
                                        value={manualData.tests_cost}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="1000"
                                    />
                                </div>

                                <div className="md:col-span-2">
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Procedures (comma separated)</label>
                                    <input
                                        type="text"
                                        name="procedures"
                                        value={manualData.procedures}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="consultation, surgery"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Procedures Cost (₹)</label>
                                    <input
                                        type="number"
                                        name="procedures_cost"
                                        value={manualData.procedures_cost}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="2000"
                                    />
                                </div>

                                <div>
                                    <label className="block text-sm font-medium text-gray-700 mb-1">Total Amount (₹)</label>
                                    <input
                                        type="number"
                                        name="total_amount"
                                        value={manualData.total_amount}
                                        onChange={handleManualChange}
                                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
                                        placeholder="3500"
                                    />
                                </div>
                            </div>

                            <button
                                onClick={handleManualSubmit}
                                disabled={loading}
                                className="w-full mt-6 bg-indigo-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-indigo-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors"
                            >
                                {loading ? 'Validating...' : 'Validate Bill'}
                            </button>
                        </div>
                    )}
                </div>

                {/* Error Display */}
                {error && (
                    <div className="bg-red-50 border-l-4 border-red-500 p-4 rounded-lg mb-6">
                        <div className="flex items-center">
                            <XCircle className="w-5 h-5 text-red-500 mr-2" />
                            <p className="text-red-700 font-medium">{error}</p>
                        </div>
                    </div>
                )}

                {/* Results Display */}
                {result && (
                    <div className="space-y-6">
                        {/* Status Card */}
                        <div className="bg-white rounded-lg shadow-md p-6">
                            <div className="flex items-center justify-between mb-4">
                                <h2 className="text-2xl font-bold text-gray-900">Validation Result</h2>
                                <StatusBadge status={result.predictions.status} />
                            </div>

                            <div className="bg-gray-50 rounded-lg p-4 mb-4">
                                <p className="text-gray-700">{result.predictions.reason}</p>
                            </div>

                            {/* Bill Details */}
                            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-6">
                                <div className="bg-blue-50 p-4 rounded-lg">
                                    <div className="flex items-center gap-2 mb-2">
                                        <User className="w-5 h-5 text-blue-600" />
                                        <span className="text-sm font-medium text-blue-900">Patient</span>
                                    </div>
                                    <p className="text-lg font-semibold text-blue-900">{result.bill_data.patient_id}</p>
                                    <p className="text-sm text-blue-700">{result.bill_data.age}Y, {result.bill_data.gender}</p>
                                </div>

                                <div className="bg-purple-50 p-4 rounded-lg">
                                    <div className="flex items-center gap-2 mb-2">
                                        <Activity className="w-5 h-5 text-purple-600" />
                                        <span className="text-sm font-medium text-purple-900">Diagnosis</span>
                                    </div>
                                    <p className="text-lg font-semibold text-purple-900 capitalize">{result.bill_data.diagnosis}</p>
                                    <p className="text-sm text-purple-700 capitalize">{result.bill_data.severity} severity</p>
                                </div>

                                <div className="bg-green-50 p-4 rounded-lg">
                                    <div className="flex items-center gap-2 mb-2">
                                        <DollarSign className="w-5 h-5 text-green-600" />
                                        <span className="text-sm font-medium text-green-900">Total Amount</span>
                                    </div>
                                    <p className="text-lg font-semibold text-green-900">₹{result.bill_data.total_amount.toLocaleString()}</p>
                                    <p className="text-sm text-green-700">{result.bill_data.duration_days} days</p>
                                </div>
                            </div>
                        </div>

                        {/* AI Analysis */}
                        {result.predictions.fraud_detection && (
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                                {/* Fraud Detection */}
                                <div className="bg-white rounded-lg shadow-md p-6">
                                    <h3 className="text-xl font-bold text-gray-900 mb-4">🔍 Fraud Detection</h3>
                                    <div className="space-y-3">
                                        <div className="flex justify-between items-center">
                                            <span className="text-gray-700">Prediction:</span>
                                            <span className={`font-semibold ${result.predictions.fraud_detection.is_fraud ? 'text-red-600' : 'text-green-600'}`}>
                                                {result.predictions.fraud_detection.is_fraud ? 'Fraudulent' : 'Legitimate'}
                                            </span>
                                        </div>
                                        <div className="flex justify-between items-center">
                                            <span className="text-gray-700">Fraud Probability:</span>
                                            <span className="font-semibold">{(result.predictions.fraud_detection.fraud_probability * 100).toFixed(1)}%</span>
                                        </div>
                                        <div className="w-full bg-gray-200 rounded-full h-2">
                                            <div
                                                className="bg-red-500 h-2 rounded-full transition-all"
                                                style={{ width: `${result.predictions.fraud_detection.fraud_probability * 100}%` }}
                                            />
                                        </div>
                                        <div className="flex justify-between items-center pt-2">
                                            <span className="text-gray-700">Confidence:</span>
                                            <span className="font-semibold text-indigo-600">{(result.predictions.fraud_detection.confidence * 100).toFixed(1)}%</span>
                                        </div>
                                    </div>
                                </div>

                                {/* Eligibility */}
                                <div className="bg-white rounded-lg shadow-md p-6">
                                    <h3 className="text-xl font-bold text-gray-900 mb-4">✅ Claim Eligibility</h3>
                                    <div className="space-y-3">
                                        <div className="flex justify-between items-center">
                                            <span className="text-gray-700">Prediction:</span>
                                            <span className={`font-semibold ${result.predictions.eligibility.is_eligible ? 'text-green-600' : 'text-red-600'}`}>
                                                {result.predictions.eligibility.is_eligible ? 'Eligible' : 'Not Eligible'}
                                            </span>
                                        </div>
                                        <div className="flex justify-between items-center">
                                            <span className="text-gray-700">Eligibility Probability:</span>
                                            <span className="font-semibold">{(result.predictions.eligibility.eligibility_probability * 100).toFixed(1)}%</span>
                                        </div>
                                        <div className="w-full bg-gray-200 rounded-full h-2">
                                            <div
                                                className="bg-green-500 h-2 rounded-full transition-all"
                                                style={{ width: `${result.predictions.eligibility.eligibility_probability * 100}%` }}
                                            />
                                        </div>
                                        <div className="flex justify-between items-center pt-2">
                                            <span className="text-gray-700">Confidence:</span>
                                            <span className="font-semibold text-indigo-600">{(result.predictions.eligibility.confidence * 100).toFixed(1)}%</span>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        )}

                        {/* Price Violations */}
                        {result.predictions.price_violations && result.predictions.price_violations.length > 0 && (
                            <div className="bg-white rounded-lg shadow-md p-6">
                                <h3 className="text-xl font-bold text-gray-900 mb-4">⚠️ Price Violations</h3>
                                <div className="space-y-2">
                                    {result.predictions.price_violations.map((violation, idx) => (
                                        <div key={idx} className="bg-red-50 border-l-4 border-red-500 p-3 rounded">
                                            <p className="font-semibold text-red-900">{violation.item}</p>
                                            <p className="text-sm text-red-700">{violation.reason}</p>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {/* Bill Breakdown */}
                        <div className="bg-white rounded-lg shadow-md p-6">
                            <h3 className="text-xl font-bold text-gray-900 mb-4">💊 Bill Breakdown</h3>
                            <div className="space-y-3">
                                {result.bill_data.medicines && (
                                    <div className="flex justify-between items-center border-b pb-2">
                                        <span className="text-gray-700">Medicines: {result.bill_data.medicines}</span>
                                        <span className="font-semibold">₹{result.bill_data.medicines_cost.toLocaleString()}</span>
                                    </div>
                                )}
                                {result.bill_data.tests && (
                                    <div className="flex justify-between items-center border-b pb-2">
                                        <span className="text-gray-700">Tests: {result.bill_data.tests}</span>
                                        <span className="font-semibold">₹{result.bill_data.tests_cost.toLocaleString()}</span>
                                    </div>
                                )}
                                {result.bill_data.procedures && (
                                    <div className="flex justify-between items-center border-b pb-2">
                                        <span className="text-gray-700">Procedures: {result.bill_data.procedures}</span>
                                        <span className="font-semibold">₹{result.bill_data.procedures_cost.toLocaleString()}</span>
                                    </div>
                                )}
                                <div className="flex justify-between items-center pt-2 text-lg">
                                    <span className="font-bold text-gray-900">Total</span>
                                    <span className="font-bold text-indigo-600">₹{result.bill_data.total_amount.toLocaleString()}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                )}
            </main>
        </div>
    );
};

export default MedicalFraudDetectionApp;