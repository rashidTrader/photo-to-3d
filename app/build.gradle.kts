plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "com.rashid.photo3d"
    compileSdk = 34
    defaultConfig {
        applicationId = "com.rashid.photo3d"
        minSdk = 26
        targetSdk = 34
        versionCode = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()
        versionName = "1." + (System.getenv("GITHUB_RUN_NUMBER") ?: "0")
        // x86_64 only for the emulator test on GitHub (the phone build stays arm)
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") + (if (project.hasProperty("withX86")) listOf("x86_64") else listOf()) }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    // one fixed key for every build, so a new APK installs as an update over the old one
    // (GitHub made a new key each build before, and Android refused those updates)
    signingConfigs {
        // the key comes from a private GitHub secret at build time and is never stored in the repo
        create("fixed") {
            storeFile = file("photo3d.keystore"); storePassword = System.getenv("KEY_PASS") ?: ""
            keyAlias = "photo3d"; keyPassword = System.getenv("KEY_PASS") ?: ""
        }
    }
    buildTypes {
        getByName("debug") { isMinifyEnabled = false; if (file("photo3d.keystore").exists()) signingConfig = signingConfigs.getByName("fixed") }
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { buildConfig = true }
    androidResources { noCompress += listOf("zip", "wasm", "onnx", "mjs", "js") }
    packaging { jniLibs { useLegacyPackaging = false } }
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.5.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test:core:1.5.0")
}
