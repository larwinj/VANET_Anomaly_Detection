// VANETAnomalyDetectionSystem.js

import React, { useState, useEffect } from 'react';
import { AlertCircle, Activity, Shield, TrendingUp, Database, Eye, Brain, BarChart3, Play, Pause, Settings } from 'lucide-react';
import { LineChart, Line, BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Area, AreaChart } from 'recharts';

const VANETAnomalyDetectionSystem = () => {
  const [isRunning, setIsRunning] = useState(false);
  const [currentTab, setCurrentTab] = useState('dashboard');
  const [detectionStats, setDetectionStats] = useState({
    totalPackets: 0,
    anomaliesDetected: 0,
    accuracy: 97.8,
    latency: 12.3
  });
  
  const [realtimeData, setRealtimeData] = useState([]);
  const [anomalyHistory, setAnomalyHistory] = useState([]);
  const [modelMetrics, setModelMetrics] = useState({
    accuracy: 97.8,
    precision: 96.5,
    recall: 98.2,
    f1Score: 97.3
  });

  // Anomaly types distribution
  const [anomalyTypes, setAnomalyTypes] = useState([
    { name: 'DoS Attack', value: 145, color: '#ef4444' },
    { name: 'Sybil Attack', value: 89, color: '#f59e0b' },
    { name: 'Replay Attack', value: 67, color: '#eab308' },
    { name: 'Message Tampering', value: 52, color: '#3b82f6' },
    { name: 'Abnormal Driving', value: 41, color: '#8b5cf6' },
    { name: 'Normal Traffic', value: 3206, color: '#10b981' }
  ]);

  // Feature importance data (SHAP values)
  const [featureImportance, setFeatureImportance] = useState([
    { feature: 'Message Frequency', importance: 0.28 },
    { feature: 'Packet Size', importance: 0.22 },
    { feature: 'Sender ID', importance: 0.18 },
    { feature: 'Location Data', importance: 0.15 },
    { feature: 'Timestamp', importance: 0.12 },
    { feature: 'Speed', importance: 0.05 }
  ]);

  // Simulate real-time data stream
  useEffect(() => {
    if (!isRunning) return;

    const interval = setInterval(() => {
      const newPacket = {
        timestamp: new Date().toLocaleTimeString(),
        packets: Math.floor(Math.random() * 100) + 200,
        anomalies: Math.floor(Math.random() * 10),
        confidence: (Math.random() * 10 + 90).toFixed(2)
      };

      setRealtimeData(prev => {
        const updated = [...prev, newPacket];
        return updated.slice(-20);
      });

      setDetectionStats(prev => ({
        ...prev,
        totalPackets: prev.totalPackets + newPacket.packets,
        anomaliesDetected: prev.anomaliesDetected + newPacket.anomalies,
        latency: (Math.random() * 5 + 10).toFixed(1)
      }));

      // Randomly add anomaly events
      if (Math.random() > 0.7) {
        const anomalyType = ['DoS Attack', 'Sybil Attack', 'Replay Attack', 'Message Tampering', 'Abnormal Driving'][Math.floor(Math.random() * 5)];
        setAnomalyHistory(prev => [{
          id: Date.now(),
          type: anomalyType,
          time: new Date().toLocaleTimeString(),
          vehicleId: `V${Math.floor(Math.random() * 1000)}`,
          severity: ['High', 'Medium', 'Low'][Math.floor(Math.random() * 3)],
          confidence: (Math.random() * 15 + 85).toFixed(1)
        }, ...prev].slice(0, 10));
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [isRunning]);

  const TabButton = ({ id, label, icon: Icon }) => (
    <button
      onClick={() => setCurrentTab(id)}
      className={`flex items-center gap-2 px-4 py-2 rounded-lg transition-all ${
        currentTab === id
          ? 'bg-blue-600 text-white shadow-lg'
          : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
      }`}
    >
      <Icon size={18} />
      <span className="font-medium">{label}</span>
    </button>
  );

  const MetricCard = ({ icon: Icon, label, value, unit, color }) => (
    <div className="bg-gray-800 rounded-xl p-6 border border-gray-700 hover:border-gray-600 transition-all">
      <div className="flex items-center justify-between mb-3">
        <div className={`p-3 rounded-lg ${color}`}>
          <Icon size={24} className="text-white" />
        </div>
      </div>
      <div className="text-3xl font-bold text-white mb-1">{value}{unit}</div>
      <div className="text-gray-400 text-sm">{label}</div>
    </div>
  );

  const DashboardView = () => (
    <div className="space-y-6">
      {/* Control Panel */}
      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-4">
            <button
              onClick={() => setIsRunning(!isRunning)}
              className={`flex items-center gap-2 px-6 py-3 rounded-lg font-semibold transition-all ${
                isRunning
                  ? 'bg-red-600 hover:bg-red-700 text-white'
                  : 'bg-green-600 hover:bg-green-700 text-white'
              }`}
            >
              {isRunning ? <Pause size={20} /> : <Play size={20} />}
              {isRunning ? 'Stop Detection' : 'Start Detection'}
            </button>
            <div className={`flex items-center gap-2 px-4 py-2 rounded-lg ${
              isRunning ? 'bg-green-900 text-green-300' : 'bg-gray-700 text-gray-400'
            }`}>
              <div className={`w-3 h-3 rounded-full ${isRunning ? 'bg-green-400 animate-pulse' : 'bg-gray-500'}`} />
              <span className="font-medium">{isRunning ? 'Active' : 'Inactive'}</span>
            </div>
          </div>
          <button className="flex items-center gap-2 px-4 py-2 bg-gray-700 hover:bg-gray-600 text-gray-300 rounded-lg transition-all">
            <Settings size={18} />
            Configure
          </button>
        </div>
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <MetricCard
          icon={Database}
          label="Total Packets Processed"
          value={detectionStats.totalPackets.toLocaleString()}
          unit=""
          color="bg-blue-600"
        />
        <MetricCard
          icon={AlertCircle}
          label="Anomalies Detected"
          value={detectionStats.anomaliesDetected}
          unit=""
          color="bg-red-600"
        />
        <MetricCard
          icon={TrendingUp}
          label="Model Accuracy"
          value={detectionStats.accuracy}
          unit="%"
          color="bg-green-600"
        />
        <MetricCard
          icon={Activity}
          label="Detection Latency"
          value={detectionStats.latency}
          unit="ms"
          color="bg-purple-600"
        />
      </div>

      {/* Real-time Traffic Analysis */}
      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
          <Activity size={24} className="text-blue-400" />
          Real-time Traffic Analysis
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <AreaChart data={realtimeData}>
            <defs>
              <linearGradient id="colorPackets" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.8}/>
                <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
              </linearGradient>
              <linearGradient id="colorAnomalies" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ef4444" stopOpacity={0.8}/>
                <stop offset="95%" stopColor="#ef4444" stopOpacity={0}/>
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
            <XAxis dataKey="timestamp" stroke="#9ca3af" />
            <YAxis stroke="#9ca3af" />
            <Tooltip 
              contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              labelStyle={{ color: '#fff' }}
            />
            <Legend />
            <Area type="monotone" dataKey="packets" stroke="#3b82f6" fillOpacity={1} fill="url(#colorPackets)" name="Total Packets" />
            <Area type="monotone" dataKey="anomalies" stroke="#ef4444" fillOpacity={1} fill="url(#colorAnomalies)" name="Anomalies" />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Anomaly Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
            <BarChart3 size={24} className="text-purple-400" />
            Anomaly Type Distribution
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie
                data={anomalyTypes}
                cx="50%"
                cy="50%"
                labelLine={false}
                label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(0)}%`}
                outerRadius={100}
                fill="#8884d8"
                dataKey="value"
              >
                {anomalyTypes.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
            <AlertCircle size={24} className="text-red-400" />
            Recent Anomalies
          </h3>
          <div className="space-y-3 max-h-[300px] overflow-y-auto">
            {anomalyHistory.length === 0 ? (
              <div className="text-center text-gray-500 py-8">
                No anomalies detected yet. Start the detection system.
              </div>
            ) : (
              anomalyHistory.map(anomaly => (
                <div key={anomaly.id} className="bg-gray-700 rounded-lg p-4 border border-gray-600">
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-semibold text-white">{anomaly.type}</span>
                    <span className={`px-3 py-1 rounded-full text-xs font-bold ${
                      anomaly.severity === 'High' ? 'bg-red-900 text-red-200' :
                      anomaly.severity === 'Medium' ? 'bg-yellow-900 text-yellow-200' :
                      'bg-blue-900 text-blue-200'
                    }`}>
                      {anomaly.severity}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-sm text-gray-400">
                    <span>Vehicle: {anomaly.vehicleId}</span>
                    <span>{anomaly.time}</span>
                  </div>
                  <div className="mt-2 flex items-center gap-2">
                    <div className="flex-1 bg-gray-600 rounded-full h-2">
                      <div 
                        className="bg-green-500 h-2 rounded-full" 
                        style={{ width: `${anomaly.confidence}%` }}
                      />
                    </div>
                    <span className="text-xs text-gray-400">{anomaly.confidence}%</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );

  const ModelView = () => (
    <div className="space-y-6">
      {/* Model Architecture */}
      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
          <Brain size={24} className="text-blue-400" />
          Hybrid TCN-BiLSTM-Attention Architecture
        </h3>
        <div className="bg-gray-900 rounded-lg p-6">
          <div className="flex flex-col md:flex-row items-center justify-between gap-4">
            <div className="bg-blue-900 text-blue-200 px-6 py-4 rounded-lg text-center flex-1">
              <div className="font-bold text-lg">Input Layer</div>
              <div className="text-sm">VANET Traffic Data</div>
              <div className="text-xs mt-1">(Batch, Time, Features)</div>
            </div>
            <div className="text-gray-400">→</div>
            <div className="bg-purple-900 text-purple-200 px-6 py-4 rounded-lg text-center flex-1">
              <div className="font-bold text-lg">TCN Block</div>
              <div className="text-sm">Temporal Features</div>
              <div className="text-xs mt-1">Dilated Convolutions</div>
            </div>
            <div className="text-gray-400">→</div>
            <div className="bg-green-900 text-green-200 px-6 py-4 rounded-lg text-center flex-1">
              <div className="font-bold text-lg">BiLSTM</div>
              <div className="text-sm">Sequential Patterns</div>
              <div className="text-xs mt-1">Bidirectional</div>
            </div>
            <div className="text-gray-400">→</div>
            <div className="bg-yellow-900 text-yellow-200 px-6 py-4 rounded-lg text-center flex-1">
              <div className="font-bold text-lg">Attention</div>
              <div className="text-sm">Feature Weighting</div>
              <div className="text-xs mt-1">Self-Attention</div>
            </div>
            <div className="text-gray-400">→</div>
            <div className="bg-red-900 text-red-200 px-6 py-4 rounded-lg text-center flex-1">
              <div className="font-bold text-lg">Output</div>
              <div className="text-sm">40+ Classes</div>
              <div className="text-xs mt-1">Softmax</div>
            </div>
          </div>
        </div>
      </div>

      {/* Model Performance Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-xl font-bold text-white mb-4">Performance Metrics</h3>
          <div className="space-y-4">
            {Object.entries(modelMetrics).map(([key, value]) => (
              <div key={key}>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-gray-300 capitalize">{key.replace(/([A-Z])/g, ' $1').trim()}</span>
                  <span className="text-white font-bold">{value}%</span>
                </div>
                <div className="bg-gray-700 rounded-full h-3">
                  <div 
                    className="bg-gradient-to-r from-blue-500 to-green-500 h-3 rounded-full transition-all duration-500"
                    style={{ width: `${value}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
            <Eye size={24} className="text-green-400" />
            SHAP Feature Importance
          </h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={featureImportance} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis type="number" stroke="#9ca3af" />
              <YAxis dataKey="feature" type="category" stroke="#9ca3af" width={120} />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '8px' }}
              />
              <Bar dataKey="importance" fill="#3b82f6" radius={[0, 8, 8, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Specifications */}
      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4">Model Specifications</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Total Parameters</div>
            <div className="text-2xl font-bold text-white">2.4M</div>
          </div>
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Training Time</div>
            <div className="text-2xl font-bold text-white">3.2 hrs</div>
          </div>
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Dataset Size</div>
            <div className="text-2xl font-bold text-white">847K samples</div>
          </div>
        </div>
      </div>
    </div>
  );

  const DatasetView = () => (
    <div className="space-y-6">
      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-2">
          <Database size={24} className="text-blue-400" />
          LuST Scenario Dataset Overview
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Total Records</div>
            <div className="text-2xl font-bold text-white">847,234</div>
          </div>
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Anomaly Classes</div>
            <div className="text-2xl font-bold text-white">40+</div>
          </div>
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Vehicles Simulated</div>
            <div className="text-2xl font-bold text-white">1,200</div>
          </div>
          <div className="bg-gray-700 rounded-lg p-4">
            <div className="text-gray-400 text-sm mb-1">Time Period</div>
            <div className="text-2xl font-bold text-white">24 hrs</div>
          </div>
        </div>
      </div>

      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4">Attack Pattern Categories</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {[
            { name: 'Denial of Service (DoS)', count: '145 variants', desc: 'Flooding, jamming, resource exhaustion' },
            { name: 'Sybil Attacks', count: '89 variants', desc: 'Multiple fake identities, position forgery' },
            { name: 'Replay Attacks', count: '67 variants', desc: 'Message duplication, timestamp manipulation' },
            { name: 'Message Tampering', count: '52 variants', desc: 'Data modification, injection attacks' },
            { name: 'Abnormal Driving', count: '41 variants', desc: 'Erratic speed, sudden stops, wrong-way' },
            { name: 'Privacy Attacks', count: '28 variants', desc: 'Location tracking, identity disclosure' }
          ].map((category, idx) => (
            <div key={idx} className="bg-gray-700 rounded-lg p-4 border border-gray-600 hover:border-blue-500 transition-all">
              <div className="flex items-center justify-between mb-2">
                <span className="font-semibold text-white">{category.name}</span>
                <span className="text-blue-400 text-sm font-bold">{category.count}</span>
              </div>
              <p className="text-gray-400 text-sm">{category.desc}</p>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
        <h3 className="text-xl font-bold text-white mb-4">Feature Engineering</h3>
        <div className="space-y-3">
          {[
            { category: 'Temporal Features', features: 'Timestamp, Message frequency, Inter-arrival time, Time-of-day' },
            { category: 'Spatial Features', features: 'GPS coordinates, Position delta, Velocity vector, Acceleration' },
            { category: 'Network Features', features: 'Packet size, Header info, Sender/Receiver ID, Hop count' },
            { category: 'Behavioral Features', features: 'Speed patterns, Lane changes, Braking events, Turn signals' }
          ].map((item, idx) => (
            <div key={idx} className="bg-gray-700 rounded-lg p-4">
              <div className="font-semibold text-blue-400 mb-2">{item.category}</div>
              <div className="text-gray-300 text-sm">{item.features}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-blue-900 to-gray-900 p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="bg-gray-800 rounded-xl p-6 mb-6 border border-gray-700 shadow-2xl">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-3">
              <div className="bg-blue-600 p-3 rounded-lg">
                <Shield size={32} className="text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-bold text-white">Intelligent VANET Anomaly Detection System</h1>
                <p className="text-gray-400">Hybrid TCN-BiLSTM-Attention with Explainable AI (SHAP)</p>
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2 text-sm text-gray-400">
            <span className="bg-gray-700 px-3 py-1 rounded-full">Luxembourg SUMO Traffic Dataset</span>
            <span className="bg-gray-700 px-3 py-1 rounded-full">40+ Anomaly Classes</span>
            <span className="bg-gray-700 px-3 py-1 rounded-full">Real-time Detection</span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="flex gap-3 mb-6 overflow-x-auto pb-2">
          <TabButton id="dashboard" label="Dashboard" icon={Activity} />
          <TabButton id="model" label="ML Model" icon={Brain} />
          <TabButton id="dataset" label="Dataset" icon={Database} />
        </div>

        {/* Content Area */}
        <div className="transition-all duration-300">
          {currentTab === 'dashboard' && <DashboardView />}
          {currentTab === 'model' && <ModelView />}
          {currentTab === 'dataset' && <DatasetView />}
        </div>

        {/* Footer */}
        <div className="mt-8 text-center text-gray-500 text-sm">
          Final Year Project - Advanced VANET Security Research
        </div>
      </div>
    </div>
  );
};

export default VANETAnomalyDetectionSystem;