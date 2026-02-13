/**
 The most atomic way to train and inference a GPT in pure, dependency-free Swift.
 This file is the complete algorithm.
 Everything else is just efficiency.
 
 Ported from @karpathy's Python microgpt
 */

import Foundation

// MARK: - Random with seed
var rngSeed: UInt64 = 42

/// Linear Congruential Generator (LCG) for deterministic random numbers.
/// Uses the same constants as PCG (Permuted Congruential Generator).
/// The &* and &+ are overflow operators (wrapping arithmetic).
func seededRandom() -> Double {
    // LCG formula: next = (a * current + c) mod 2^64 (implicit due to UInt64 overflow)
    rngSeed = rngSeed &* 6364136223846793005 &+ 1442695040888963407
    // Right-shift by 33 bits to get higher-quality bits, normalize to [0, 1)
    return Double(rngSeed >> 33) / Double(1 << 31)
}

/// Box-Muller transform: converts two uniform random numbers into a Gaussian.
/// This is how we initialize neural network weights with a normal distribution.
func gaussianRandom(mean: Double = 0, std: Double = 1) -> Double {
    let u1 = seededRandom()
    let u2 = seededRandom()
    // Box-Muller formula: z = sqrt(-2*ln(u1)) * cos(2*pi*u2) gives standard normal
    let z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
    return z0 * std + mean
}

/// Fisher-Yates shuffle algorithm for unbiased random permutation.
/// Iterates backward, swapping each element with a random earlier element.
func shuffled<T>(_ array: [T]) -> [T] {
    var result = array
    for i in stride(from: result.count - 1, through: 1, by: -1) {
        let j = Int(seededRandom() * Double(i + 1)) // random index in [0, i]
        result.swapAt(i, j)
    }
    return result
}

// MARK: - Autograd Value
/// A node in the computation graph that tracks both its value and gradient.
/// This enables automatic differentiation (backpropagation) through the chain rule.
/// Each operation creates a new Value that remembers its inputs (children) and
/// partial derivatives (localGrads) needed for the backward pass.
class Value {
    var data: Double                    // The scalar value computed in forward pass
    var grad: Double = 0                // Gradient of loss w.r.t. this node (computed in backward pass)
    private var children: [Value]       // Input nodes that produced this value
    private var localGrads: [Double]    // ∂(this)/∂(child) for each child - the local derivatives
    
    init(_ data: Double, children: [Value] = [], localGrads: [Double] = []) {
        self.data = data
        self.children = children
        self.localGrads = localGrads
    }
    
    // Addition: d(a+b)/da = 1, d(a+b)/db = 1
    static func + (lhs: Value, rhs: Value) -> Value {
        return Value(lhs.data + rhs.data, children: [lhs, rhs], localGrads: [1, 1])
    }
    
    static func + (lhs: Value, rhs: Double) -> Value {
        return lhs + Value(rhs)
    }
    
    static func + (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) + rhs
    }
    
    // Multiplication: d(a*b)/da = b, d(a*b)/db = a (product rule)
    static func * (lhs: Value, rhs: Value) -> Value {
        return Value(lhs.data * rhs.data, children: [lhs, rhs], localGrads: [rhs.data, lhs.data])
    }
    
    static func * (lhs: Value, rhs: Double) -> Value {
        return lhs * Value(rhs)
    }
    
    static func * (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) * rhs
    }
    
    static func - (lhs: Value, rhs: Value) -> Value {
        return lhs + (rhs * -1)
    }
    
    static func - (lhs: Value, rhs: Double) -> Value {
        return lhs - Value(rhs)
    }
    
    static func - (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) - rhs
    }
    
    static func / (lhs: Value, rhs: Value) -> Value {
        return lhs * rhs.pow(-1)
    }
    
    static func / (lhs: Value, rhs: Double) -> Value {
        return lhs / Value(rhs)
    }
    
    static func / (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) / rhs
    }
    
    static prefix func - (value: Value) -> Value {
        return value * -1
    }
    
    // Power: d(x^n)/dx = n * x^(n-1) (power rule)
    func pow(_ other: Double) -> Value {
        return Value(Foundation.pow(data, other), children: [self], localGrads: [other * Foundation.pow(data, other - 1)])
    }
    
    // Log: d(ln(x))/dx = 1/x
    func log() -> Value {
        return Value(Foundation.log(data), children: [self], localGrads: [1 / data])
    }
    
    // Exp: d(e^x)/dx = e^x (exponential is its own derivative)
    func exp() -> Value {
        let e = Foundation.exp(data)
        return Value(e, children: [self], localGrads: [e])
    }
    
    // ReLU: derivative is 1 if x > 0, else 0 (step function)
    func relu() -> Value {
        return Value(max(0, data), children: [self], localGrads: [data > 0 ? 1 : 0])
    }
    
    /// Backpropagation: compute gradients for all nodes in the computation graph.
    /// Uses topological sort to ensure we process nodes in the correct order
    /// (a node's gradient must be fully computed before propagating to its children).
    func backward() {
        var topo: [Value] = []
        var visited = Set<ObjectIdentifier>()
        
        // Build topological ordering via DFS (post-order traversal)
        // Children are added before parents, so reversing gives correct order
        func buildTopo(_ v: Value) {
            let id = ObjectIdentifier(v)
            if !visited.contains(id) {
                visited.insert(id)
                for child in v.children {
                    buildTopo(child)
                }
                topo.append(v)
            }
        }
        
        buildTopo(self)
        self.grad = 1  // dL/dL = 1 (gradient of loss w.r.t. itself)
        
        // Chain rule: propagate gradients backward through the graph
        // For each node: child.grad += local_grad * parent.grad
        for v in topo.reversed() {
            for (child, localGrad) in zip(v.children, v.localGrads) {
                child.grad += localGrad * v.grad
            }
        }
    }
}

// MARK: - Neural Network Operations

/// Linear layer (matrix-vector multiplication): y = W @ x
/// Each row of W produces one output by dot product with input x.
/// No bias term (following GPT-2 simplification).
func linear(_ x: [Value], _ w: [[Value]]) -> [Value] {
    return w.map { wo in
        // Dot product of weight row with input vector
        zip(wo, x).reduce(Value(0)) { acc, pair in acc + pair.0 * pair.1 }
    }
}

/// Softmax: converts logits to probabilities that sum to 1.
/// softmax(x_i) = exp(x_i) / sum(exp(x_j))
/// Subtracting max for numerical stability (prevents overflow in exp).
func softmax(_ logits: [Value]) -> [Value] {
    let maxVal = logits.map { $0.data }.max() ?? 0  // For numerical stability
    let exps = logits.map { ($0 - maxVal).exp() }   // exp(x - max) won't overflow
    let total = exps.reduce(Value(0), +)            // Normalization constant
    return exps.map { $0 / total }                  // Normalized probabilities
}

/// RMSNorm (Root Mean Square Layer Normalization).
/// Simpler than LayerNorm - no mean subtraction, just scale by 1/RMS.
/// RMSNorm(x) = x / sqrt(mean(x^2) + epsilon)
func rmsnorm(_ x: [Value]) -> [Value] {
    let ms = x.reduce(Value(0)) { acc, xi in acc + xi * xi } / Double(x.count)  // mean(x^2)
    let scale = (ms + 1e-5).pow(-0.5)  // 1/sqrt(ms + eps), epsilon for numerical stability
    return x.map { $0 * scale }
}

// MARK: - Model Configuration
let nEmbd = 16          // Embedding dimension (hidden size)
let nHead = 4           // Number of attention heads
let nLayer = 1          // Number of transformer blocks
let blockSize = 16      // Maximum sequence length (context window)
let headDim = nEmbd / nHead  // Dimension per attention head

// MARK: - State Dictionary
/// Global parameter storage (like PyTorch's state_dict)
var stateDict: [String: [[Value]]] = [:]

/// Initialize a weight matrix with Gaussian random values.
/// Small std (0.08) prevents exploding gradients at initialization.
func matrix(nout: Int, nin: Int, std: Double = 0.08) -> [[Value]] {
    return (0..<nout).map { _ in
        (0..<nin).map { _ in Value(gaussianRandom(std: std)) }
    }
}

// MARK: - GPT Model
/// GPT forward pass for a single token (autoregressive generation).
/// Processes one token at a time, caching keys/values for efficiency (KV cache).
/// Returns logits over vocabulary for next-token prediction.
func gpt(tokenId: Int, posId: Int, keys: inout [[[ Value]]], values: inout [[[Value]]]) -> [Value] {
    let tokEmb = stateDict["wte"]![tokenId]  // Token embedding lookup
    let posEmb = stateDict["wpe"]![posId]    // Positional embedding lookup
    var x = zip(tokEmb, posEmb).map { $0 + $1 }  // Combine token + position info
    x = rmsnorm(x)  // Pre-norm architecture (normalize before each block)
    
    for li in 0..<nLayer {
        // 1) Multi-head attention block
        let xResidual1 = x  // Save for residual connection
        x = rmsnorm(x)
        // Project input to queries, keys, values
        let q = linear(x, stateDict["layer\(li).attn_wq"]!)  // What am I looking for?
        let k = linear(x, stateDict["layer\(li).attn_wk"]!)  // What do I contain?
        let v = linear(x, stateDict["layer\(li).attn_wv"]!)  // What info do I provide?
        // KV cache: store keys/values for all previous positions
        // This avoids recomputing them during autoregressive generation
        keys[li].append(k)
        values[li].append(v)
        
        // Multi-head attention: split embedding into nHead independent attention heads
        // Each head attends to different aspects of the sequence
        var xAttn: [Value] = []
        for h in 0..<nHead {
            let hs = h * headDim  // Head start index
            // Extract this head's slice of Q, K, V
            let qH = Array(q[hs..<(hs + headDim)])
            let kH = keys[li].map { Array($0[hs..<(hs + headDim)]) }  // All cached keys for this head
            let vH = values[li].map { Array($0[hs..<(hs + headDim)]) }  // All cached values for this head
            
            // Scaled dot-product attention: score = (Q · K) / sqrt(d_k)
            // Scaling prevents dot products from growing too large with high dimensions
            let attnLogits = kH.map { kT in
                zip(qH, kT).reduce(Value(0)) { acc, pair in acc + pair.0 * pair.1 } / sqrt(Double(headDim))
            }
            let attnWeights = softmax(attnLogits)  // Convert scores to probabilities
            
            // Weighted sum of values based on attention weights
            let headOut = (0..<headDim).map { j in
                zip(attnWeights, vH).reduce(Value(0)) { acc, pair in acc + pair.0 * pair.1[j] }
            }
            xAttn.append(contentsOf: headOut)  // Concatenate head outputs
        }
        
        x = linear(xAttn, stateDict["layer\(li).attn_wo"]!)  // Project concatenated heads back to d_model
        x = zip(x, xResidual1).map { $0 + $1 }  // Residual connection (helps gradient flow)
        
        // 2) MLP block (feed-forward network)
        // Expands to 4x hidden dim, applies nonlinearity, projects back
        let xResidual2 = x
        x = rmsnorm(x)
        x = linear(x, stateDict["layer\(li).mlp_fc1"]!)  // Expand: d_model -> 4*d_model
        x = x.map { $0.relu() }  // Non-linearity (original GPT-2 uses GELU)
        x = linear(x, stateDict["layer\(li).mlp_fc2"]!)  // Contract: 4*d_model -> d_model
        x = zip(x, xResidual2).map { $0 + $1 }  // Residual connection
    }
    
    // Language model head: project hidden state to vocabulary logits
    let logits = linear(x, stateDict["lm_head"]!)
    return logits  // Unnormalized log-probabilities over vocabulary
}

// MARK: - Main
func main() {
    // Let there be an input dataset
    let inputPath = "input.txt"
    if !FileManager.default.fileExists(atPath: inputPath) {
        let namesUrl = URL(string: "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt")!
        do {
            let data = try Data(contentsOf: namesUrl)
            try data.write(to: URL(fileURLWithPath: inputPath))
        } catch {
            print("Failed to download input: \(error)")
            return
        }
    }
    
    guard let content = try? String(contentsOfFile: inputPath, encoding: .utf8) else {
        print("Failed to read input file")
        return
    }
    
    var docs = content.split(separator: "\n").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    docs = shuffled(docs)
    print("num docs: \(docs.count)")
    
    // Let there be a Tokenizer
    // Character-level tokenizer: each unique character becomes a token ID
    let uchars = Array(Set(docs.joined())).sorted()  // Sorted unique characters
    let BOS = uchars.count  // Special "Beginning of Sequence" token ID (also used as EOS)
    let vocabSize = uchars.count + 1  // +1 for the BOS token
    print("vocab size: \(vocabSize)")
    
    // Initialize the parameters
    stateDict["wte"] = matrix(nout: vocabSize, nin: nEmbd)
    stateDict["wpe"] = matrix(nout: blockSize, nin: nEmbd)
    stateDict["lm_head"] = matrix(nout: vocabSize, nin: nEmbd)
    
    for i in 0..<nLayer {
        stateDict["layer\(i).attn_wq"] = matrix(nout: nEmbd, nin: nEmbd)
        stateDict["layer\(i).attn_wk"] = matrix(nout: nEmbd, nin: nEmbd)
        stateDict["layer\(i).attn_wv"] = matrix(nout: nEmbd, nin: nEmbd)
        stateDict["layer\(i).attn_wo"] = matrix(nout: nEmbd, nin: nEmbd)
        stateDict["layer\(i).mlp_fc1"] = matrix(nout: 4 * nEmbd, nin: nEmbd)
        stateDict["layer\(i).mlp_fc2"] = matrix(nout: nEmbd, nin: 4 * nEmbd)
    }
    
    var params: [Value] = []
    for key in stateDict.keys.sorted() {
        for row in stateDict[key]! {
            params.append(contentsOf: row)
        }
    }
    print("num params: \(params.count)")
    
    // Let there be Adam optimizer
    // Adam: Adaptive Moment Estimation - combines momentum + RMSprop
    let learningRate = 0.01
    let beta1 = 0.85    // Exponential decay rate for first moment (momentum)
    let beta2 = 0.99    // Exponential decay rate for second moment (squared gradients)
    let epsAdam = 1e-8  // Small constant to prevent division by zero
    var m = [Double](repeating: 0, count: params.count)  // First moment buffer (running mean of gradients)
    var v = [Double](repeating: 0, count: params.count)  // Second moment buffer (running mean of squared gradients)
    
    // Training loop
    let numSteps = 1000
    for step in 0..<numSteps {
        let doc = docs[step % docs.count]
        // Tokenize: BOS + characters + BOS (BOS acts as both start and end token)
        var tokens = [BOS] + doc.map { uchars.firstIndex(of: $0)! } + [BOS]
        let n = min(blockSize, tokens.count - 1)  // Number of predictions to make
        
        // Initialize empty KV cache for this sequence
        var keys = (0..<nLayer).map { _ in [[Value]]() }
        var values = (0..<nLayer).map { _ in [[Value]]() }
        var losses: [Value] = []
        
        // Process each position in the sequence
        for posId in 0..<n {
            let tokenId = tokens[posId]      // Input token
            let targetId = tokens[posId + 1] // Target: next token (teacher forcing)
            let logits = gpt(tokenId: tokenId, posId: posId, keys: &keys, values: &values)
            let probs = softmax(logits)
            // Cross-entropy loss: -log(probability of correct token)
            let lossT = -probs[targetId].log()
            losses.append(lossT)
        }
        
        // Average loss over sequence (equivalent to cross-entropy over all positions)
        let loss = (1.0 / Double(n)) * losses.reduce(Value(0), +)
        
        // Backward pass
        loss.backward()
        
        // Adam optimizer update with bias correction
        let lrT = learningRate * (1 - Double(step) / Double(numSteps))  // Linear LR decay
        for i in 0..<params.count {
            // Update biased first moment estimate: m = β1*m + (1-β1)*g
            m[i] = beta1 * m[i] + (1 - beta1) * params[i].grad
            // Update biased second moment estimate: v = β2*v + (1-β2)*g²
            v[i] = beta2 * v[i] + (1 - beta2) * params[i].grad * params[i].grad
            // Bias correction: compensates for zero initialization of m and v
            let mHat = m[i] / (1 - Foundation.pow(beta1, Double(step + 1)))
            let vHat = v[i] / (1 - Foundation.pow(beta2, Double(step + 1)))
            // Update: θ = θ - lr * m_hat / (sqrt(v_hat) + ε)
            params[i].data -= lrT * mHat / (sqrt(vHat) + epsAdam)
            params[i].grad = 0  // Reset gradient for next iteration
        }
        
        print("step \(String(format: "%4d", step + 1)) / \(numSteps) | loss \(String(format: "%.4f", loss.data))")
    }
    
    // Inference: generate new text by sampling from the model
    // Temperature controls randomness: low = more deterministic, high = more random
    let temperature = 0.5  // Range (0, 1]: lower = sharper distribution, higher = more uniform
    print("\n--- inference (new, hallucinated names) ---")
    
    for sampleIdx in 0..<20 {
        var keys = (0..<nLayer).map { _ in [[Value]]() }
        var values = (0..<nLayer).map { _ in [[Value]]() }
        var tokenId = BOS
        var sample: [Character] = []
        
        for posId in 0..<blockSize {
            let logits = gpt(tokenId: tokenId, posId: posId, keys: &keys, values: &values)
            // Temperature scaling: dividing logits by T before softmax
            // T < 1 sharpens distribution (more confident), T > 1 flattens (more random)
            let scaledLogits = logits.map { $0 / temperature }
            let probs = softmax(scaledLogits)
            let weights = probs.map { $0.data }  // Extract raw probabilities for sampling
            
            // Weighted random choice (categorical sampling)
            // Uses inverse transform sampling: pick index where cumulative prob exceeds random value
            let r = seededRandom()
            var cumSum = 0.0
            var nextTokenId = 0
            for (idx, w) in weights.enumerated() {
                cumSum += w
                if r < cumSum {
                    nextTokenId = idx
                    break
                }
            }
            tokenId = nextTokenId
            
            if tokenId == BOS {
                break
            }
            sample.append(uchars[tokenId])
        }
        
        print("sample \(String(format: "%2d", sampleIdx + 1)): \(String(sample))")
    }
}

main()
