package main

import rl "vendor:raylib"
import "core:math"
import "core:math/rand"
import "core:math/linalg"

NETWORK_SIZE :: 40
LEARNING_RATE :: 0.2
LAMBDA :: 5
ITERATIONS :: 8000
RADIUS :: 5

Neuron :: struct
{
    weights : [3]f32,
}

SphereRandomPoints :: proc() -> [3]f32
{
    x := rand.float32_normal(0.0, 1.0)
    y := rand.float32_normal(0.0, 1.0)
    z := rand.float32_normal(0.0, 1.0)
    
    v := [3]f32{x, y, z}

    return linalg.normalize(v) * RADIUS
}

Gauss :: proc(w: [2]f32, v: [2]f32, currentLambda: f32) -> f32
{
    distance := (w[0] - v[0]) * (w[0] - v[0]) + (w[1] - v[1]) * (w[1] - v[1])

    if currentLambda <= 0.001 
    { 
        return 0.0 
    }

    return math.exp(-distance / (2 * currentLambda * currentLambda))
}

Train :: proc(neurons :[]Neuron, iter :int)
{
    target := SphereRandomPoints()

    vIdx := 0 //najblizszy sasiad P (targetu)
    minDist :f32 = max(f32)
    
    for i in 0..<len(neurons)
    {
        dist := linalg.distance(neurons[i].weights, target)//do zmiany

        if dist < minDist
        {
            minDist = dist
            vIdx = i
        }
    }

    //t := f32(iter) / f32(ITERATIONS)
    //alpha := 1 - (t - 1)/ITERATIONS

    t := f32(iter) / f32(ITERATIONS)
    alpha := (1 - (t - 1)/ITERATIONS) * LEARNING_RATE //zmien to
    //alpha := LEARNING_RATE * (1.0 - t)
    current_lambda := f32(LAMBDA) * (1.0 - t)

    v_x := vIdx % NETWORK_SIZE
    v_y := vIdx / NETWORK_SIZE

    for y in 0..<NETWORK_SIZE
    {
        for x in 0..<NETWORK_SIZE
        {
            idx := y * NETWORK_SIZE + x

            gaussF := Gauss({f32(x), f32(y)}, {f32(v_x), f32(v_y)}, current_lambda)

            neurons[idx].weights += alpha * gaussF * (target - neurons[idx].weights)
            if linalg.length(neurons[idx].weights) > 0.0 
            {
                neurons[idx].weights = linalg.normalize(neurons[idx].weights) * RADIUS
            }
        }
    }

}

main :: proc()
{
    rl.InitWindow(1280, 720, "Kohonen net")
    defer rl.CloseWindow()
    
    rl.SetTargetFPS(60)
    rl.DisableCursor()
    
    neurons : [NETWORK_SIZE * NETWORK_SIZE]Neuron = {}

    for i in 0..<len(neurons)
    {
        neurons[i].weights = {
            rand.float32_range(-0.3, 0.3),
            rand.float32_range(-0.3, 0.3),
            rand.float32_range(-0.3, 0.3)
        }
    }

    camera : rl.Camera3D = 
    {
        position = {10, 10, 10},
        target = {0.0, 0.0, 0.0},
        up = {0.0, 1.0, 0.0},
        fovy = 45.0,
        projection = .PERSPECTIVE,
    }

    currentIter := 0
    for !rl.WindowShouldClose()
    {
        rl.UpdateCamera(&camera, .FREE)

        if currentIter < ITERATIONS
        {
            for i in 0..<300
            {
                if (currentIter >= ITERATIONS) 
                { 
                    break 
                }
                Train(neurons[:], currentIter)
                currentIter += 1
            }
        }

        rl.BeginDrawing()
        rl.ClearBackground(rl.BLACK)
        
        rl.BeginMode3D(camera)

        for y in 0..<NETWORK_SIZE 
        {
            for x in 0..<NETWORK_SIZE 
            {
                idx := y * NETWORK_SIZE + x

                if x < NETWORK_SIZE - 1 && y < NETWORK_SIZE -1
                {
                    rl.DrawSphere(neurons[idx].weights, 0.01, rl.RED)
                }
                
                //Połączenia poziome w strukturze siatki
                //if x < NETWORK_SIZE - 1 {
                //    rl.DrawLine3D(neurons[idx].weights, neurons[idx + 1].weights, rl.LIME)
                //}
                // Połączenia pionowe w strukturze siatki
                //if y < NETWORK_SIZE - 1 {
                //    rl.DrawLine3D(neurons[idx].weights, neurons[idx + NETWORK_SIZE].weights, rl.LIME)
                //}
            }
        }

        //rl.DrawSphereWires({0.0, 0.0, 0.0}, RADIUS, 32, 32, rl.WHITE)
        rl.DrawGrid(20, 2.0)
        rl.EndMode3D()

        rl.EndDrawing()
    }

}