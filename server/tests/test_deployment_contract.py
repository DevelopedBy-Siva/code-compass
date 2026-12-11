import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SERVER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVER_ROOT.parent
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from server_app import app
from src.config import Settings
from src.repo_fetcher import RepoFetcher


class DeploymentContractTests(unittest.TestCase):
    def test_ci_runs_tests_and_publication_is_explicitly_publish_only(self):
        workflow = (REPOSITORY_ROOT / ".github/workflows/ci-cd.yml").read_text(
            encoding="utf-8"
        )

        self.assertNotIn('BUILD_ONLY: "true"', workflow)
        self.assertIn("  pull_request:", workflow)
        self.assertIn("  unit-tests:", workflow)
        self.assertIn("    services:\n      redis:", workflow)
        self.assertIn("  frontend-build:", workflow)
        self.assertIn("    needs: [unit-tests, frontend-build]", workflow)
        self.assertIn("  cpu-container-test:", workflow)
        self.assertIn("  gpu-container-test:", workflow)
        self.assertIn("        type: boolean", workflow)
        self.assertIn(
            "github.event_name == 'workflow_dispatch' && inputs.publish_images && "
            "github.ref == 'refs/heads/v4'",
            workflow,
        )
        self.assertNotIn("refs/heads/main", workflow)
        self.assertIn("terraform fmt -check -recursive infra/terraform", workflow)
        self.assertIn("terraform -chdir=infra/terraform validate", workflow)
        self.assertIn("cpu-only", workflow)
        self.assertIn("cpu-and-inference", workflow)
        self.assertNotIn("deploy-infra.sh", workflow)
        self.assertNotIn("code-compass-infra.yaml", workflow)
        self.assertIn("    environment: production", workflow)
        self.assertIn("this does not deploy them", workflow)
        self.assertIn("No Deployment Attempted", workflow)

    def test_terraform_defines_cloudfront_vpc_origin_redis_ec2_and_staged_toggles(self):
        tf_dir = REPOSITORY_ROOT / "infra/terraform"
        tf_text = "\n".join(
            path.read_text(encoding="utf-8") for path in sorted(tf_dir.glob("*.tf"))
        )
        variables_text = (tf_dir / "variables.tf").read_text(encoding="utf-8")

        self.assertIn('resource "aws_cloudfront_vpc_origin" "alb"', tf_text)
        self.assertIn('resource "aws_cloudfront_distribution" "api"', tf_text)
        self.assertIn("internal                   = true", tf_text)
        self.assertIn("Managed-CachingDisabled", tf_text)
        self.assertIn("Managed-AllViewerExceptHostHeader", tf_text)
        self.assertIn('output "backend_api_url"', tf_text)
        self.assertIn("refs/heads/v4", tf_text)
        self.assertNotIn("aws_acm_certificate", tf_text)
        self.assertNotIn("aws_route53_record", tf_text)
        self.assertIn("default     = 8192", tf_text)
        self.assertIn("default     = 2048", tf_text)
        self.assertIn("deployment_minimum_healthy_percent = var.ecs_deployment_minimum_healthy_percent", tf_text)
        self.assertIn("deployment_maximum_percent         = var.ecs_deployment_maximum_percent", tf_text)
        self.assertIn('resource "aws_appautoscaling_target" "ecs"', tf_text)
        self.assertIn(
            'resource "aws_appautoscaling_policy" "ecs_alb_request_count"', tf_text
        )
        self.assertIn('predefined_metric_type = "ALBRequestCountPerTarget"', tf_text)
        self.assertIn(
            'resource_label         = "${aws_lb.internal.arn_suffix}/${aws_lb_target_group.api.arn_suffix}"',
            tf_text,
        )
        self.assertIn("target_value       = var.ecs_alb_request_count_target", tf_text)
        self.assertIn("count = var.enable_ecs_service && var.enable_ecs_autoscaling ? 1 : 0", tf_text)
        self.assertIn("max_capacity       = var.ecs_max_capacity", tf_text)
        self.assertIn("min_capacity       = var.ecs_min_capacity", tf_text)
        self.assertIn("scale_out_cooldown = var.ecs_scale_out_cooldown_seconds", tf_text)
        self.assertIn("scale_in_cooldown  = var.ecs_scale_in_cooldown_seconds", tf_text)
        self.assertRegex(
            variables_text,
            r'variable "enable_ecs_autoscaling" \{(?s:.*?)default\s+= false',
        )
        self.assertRegex(
            variables_text,
            r'variable "ecs_min_capacity" \{(?s:.*?)default\s+= 1(?s:.*?)'
            r'var\.ecs_min_capacity >= 1 && var\.ecs_min_capacity <= 10',
        )
        self.assertRegex(
            variables_text,
            r'variable "ecs_max_capacity" \{(?s:.*?)default\s+= 3(?s:.*?)'
            r'var\.ecs_max_capacity >= 1 && var\.ecs_max_capacity <= 10',
        )
        self.assertRegex(
            variables_text,
            r'variable "ecs_alb_request_count_target" \{(?s:.*?)default\s+= 100',
        )
        self.assertRegex(
            variables_text,
            r'variable "ecs_scale_out_cooldown_seconds" \{(?s:.*?)default\s+= 120',
        )
        self.assertRegex(
            variables_text,
            r'variable "ecs_scale_in_cooldown_seconds" \{(?s:.*?)default\s+= 300',
        )
        self.assertNotIn('resource "aws_appautoscaling_policy" "ecs_cpu"', tf_text)
        self.assertIn('resource "aws_appautoscaling_target" "sagemaker"', tf_text)
        self.assertIn('resource "aws_appautoscaling_policy" "sagemaker"', tf_text)
        self.assertIn("enable_ecs_multi_replica", tf_text)
        self.assertIn("enable_sagemaker_capacity_target", tf_text)
        self.assertIn("enable_sagemaker_autoscaling", tf_text)
        self.assertIn("ignore_changes = [desired_count]", tf_text)
        # Dedicated EC2 Redis + staged migration toggles and sidecar rollback support.
        self.assertIn('resource "aws_instance" "redis"', tf_text)
        self.assertIn('default     = "t4g.micro"', tf_text)
        self.assertIn("http_tokens                 = \"required\"", tf_text)
        self.assertIn("encrypted             = true", tf_text)
        self.assertIn("AmazonSSMManagedInstanceCore", tf_text)
        self.assertIn('resource "aws_secretsmanager_secret" "redis_url"', tf_text)
        self.assertIn("code-compass/${var.environment}/redis-url", tf_text)
        self.assertIn("--maxmemory 256mb --maxmemory-policy allkeys-lru", tf_text)
        self.assertIn("var.use_external_redis ? []", tf_text)
        self.assertIn('name = "REDIS_URL", valueFrom = aws_secretsmanager_secret.redis_url.arn', tf_text)
        self.assertIn('"redis://127.0.0.1:6379/0"', tf_text)
        self.assertIn("bedrock:InvokeModelWithResponseStream", tf_text)
        self.assertIn("enable_redis_ec2", tf_text)
        self.assertIn("use_external_redis", tf_text)
        self.assertIn("enable_sagemaker_endpoint", tf_text)
        self.assertIn("enable_ecs_service", tf_text)
        self.assertIn("force_delete         = true", tf_text)

    def test_sagemaker_build_and_push_enforce_docker_v2_manifest(self):
        build_script = (REPOSITORY_ROOT / "scripts/build.sh").read_text(encoding="utf-8")
        push_script = (REPOSITORY_ROOT / "scripts/push.sh").read_text(encoding="utf-8")
        self.assertIn("--provenance=false", build_script)
        self.assertIn("--sbom=false", build_script)
        self.assertIn("oci-mediatypes=false", build_script)
        self.assertIn("application/vnd.docker.distribution.manifest.v2+json", push_script)

    def test_cuda_requirement_is_scoped_to_sagemaker_deployment(self):
        dockerfile = (SERVER_ROOT / "Dockerfile").read_text(encoding="utf-8")
        cpu_dockerfile = (SERVER_ROOT / "Dockerfile.cpu").read_text(encoding="utf-8")
        cpu_requirements = (SERVER_ROOT / "requirements-cpu.txt").read_text(
            encoding="utf-8"
        )
        local_test = (REPOSITORY_ROOT / "scripts/test-local-sagemaker.sh").read_text(
            encoding="utf-8"
        )
        sagemaker_tf = (REPOSITORY_ROOT / "infra/terraform/sagemaker.tf").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("REQUIRE_CUDA=1", dockerfile)
        self.assertIn('REQUIRE_CUDA="${REQUIRE_CUDA:-0}"', local_test)
        self.assertIn('REQUIRE_CUDA                    = "1"', sagemaker_tf)
        self.assertIn("requirements-cpu.txt", cpu_dockerfile)
        self.assertNotIn("torch==", cpu_requirements)
        self.assertNotIn("transformers==", cpu_requirements)

    def test_cpu_and_inference_service_entrypoints_are_available(self):
        cpu_dockerfile = (SERVER_ROOT / "Dockerfile.cpu").read_text(encoding="utf-8")
        gpu_dockerfile = (SERVER_ROOT / "Dockerfile").read_text(encoding="utf-8")
        build_script = (REPOSITORY_ROOT / "scripts/build.sh").read_text(
            encoding="utf-8"
        )
        push_script = (REPOSITORY_ROOT / "scripts/push.sh").read_text(
            encoding="utf-8"
        )
        sagemaker_tf = (REPOSITORY_ROOT / "infra/terraform/sagemaker.tf").read_text(
            encoding="utf-8"
        )
        inference_smoke = (
            REPOSITORY_ROOT / "scripts/test-inference-endpoint.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("APP_MODULE=server_app:app", cpu_dockerfile)
        self.assertIn("ARG APP_MODULE=server_app:app", gpu_dockerfile)
        self.assertIn("inference_app:app", build_script)
        self.assertIn("SERVICE must be one of: legacy, inference, cpu", build_script)
        self.assertIn("ECR_INFERENCE_REPOSITORY", push_script)
        self.assertIn("initial_instance_count                            = var.sagemaker_initial_instance_count", sagemaker_tf)
        self.assertIn("var.sagemaker_endpoint_name", sagemaker_tf)
        self.assertIn("sagemaker:variant:DesiredInstanceCount", sagemaker_tf)
        self.assertIn('"action":"metadata"', inference_smoke)
        self.assertIn('action:"embed_text"', inference_smoke)
        self.assertIn('action:"score_relevance_batch"', inference_smoke)

    def test_cpu_app_import_does_not_load_gpu_libraries(self):
        script = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split(".", 1)[0] in {"torch", "transformers"}:
        raise AssertionError(f"GPU library imported by CPU app: {name}")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import server_app
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=SERVER_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_production_image_excludes_evaluation_suite(self):
        dockerignore = (SERVER_ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn("evals/", dockerignore)

    def test_sagemaker_routes_are_registered(self):
        routes = {(route.path, method) for route in app.routes for method in route.methods}
        self.assertIn(("/ping", "GET"), routes)
        self.assertIn(("/ping", "POST"), routes)
        self.assertIn(("/invocations", "POST"), routes)

    def test_profiling_flag_is_forwarded_to_container_runtimes(self):
        local_test = (REPOSITORY_ROOT / "scripts/test-local-sagemaker.sh").read_text(
            encoding="utf-8"
        )
        sagemaker_tf = (REPOSITORY_ROOT / "infra/terraform/sagemaker.tf").read_text(
            encoding="utf-8"
        )
        ecs_tf = (REPOSITORY_ROOT / "infra/terraform/ecs.tf").read_text(
            encoding="utf-8"
        )

        self.assertIn('ENABLE_PROFILING="${ENABLE_PROFILING:-false}"', local_test)
        self.assertIn('ENABLE_PROFILING                = "false"', sagemaker_tf)
        self.assertIn('{ name = "ENABLE_PROFILING", value = "false" }', ecs_tf)

    def test_settings_validate_required_qdrant_url(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "QDRANT_URL is required"):
                Settings.from_env()

    def test_settings_are_environment_driven(self):
        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "CORS_ORIGINS": "https://demo.example,https://preview.example",
                "BEDROCK_MODEL_ID": "provider.model-v1",
                "BEDROCK_REGION": "us-east-2",
                "AWS_REGION": "us-east-1",
                "RERANKER_LOGITS_MODE": "last_token_logits",
                "RAG_RERANK_BATCH_SIZE": "16",
            },
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.qdrant_url, "https://qdrant.example")
        self.assertEqual(settings.bedrock_model_id, "provider.model-v1")
        self.assertEqual(settings.bedrock_region, "us-east-2")
        self.assertEqual(settings.aws_region, "us-east-1")
        self.assertEqual(settings.reranker_logits_mode, "last_token_logits")
        self.assertEqual(settings.rerank_batch_size, 16)
        self.assertEqual(len(settings.cors_origins), 2)

    def test_remote_inference_requires_an_endpoint_name(self):
        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "sagemaker",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME is required",
            ):
                Settings.from_env()

        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "sagemaker",
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME": "code-compass-inference",
            },
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.inference_mode, "sagemaker")
        self.assertEqual(
            settings.sagemaker_endpoint_name,
            "code-compass-inference",
        )

    def test_http_inference_requires_valid_service_url(self):
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "https://qdrant.example", "INFERENCE_MODE": "http"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "INFERENCE_SERVICE_URL is required"):
                Settings.from_env()

        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "http",
                "INFERENCE_SERVICE_URL": "http://127.0.0.1:8081",
                "QWEN_EMBEDDING_BATCH_SIZE": "16",
            },
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.inference_mode, "http")
        self.assertEqual(settings.inference_service_url, "http://127.0.0.1:8081")
        self.assertEqual(settings.embedding_batch_size, 16)

    def test_reranker_logits_mode_defaults_to_full_logits(self):
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "https://qdrant.example"},
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.reranker_logits_mode, "full_logits")

    def test_production_sagemaker_requires_proxy_shared_secret(self):
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "sagemaker",
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME": "code-compass-inference",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "PROXY_SHARED_SECRET is required"):
                Settings.from_env()

        with patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "QDRANT_URL": "https://qdrant.example",
                "INFERENCE_MODE": "sagemaker",
                "SAGEMAKER_INFERENCE_ENDPOINT_NAME": "code-compass-inference",
                "PROXY_SHARED_SECRET": "high-entropy-secret",
            },
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(settings.proxy_shared_secret, "high-entropy-secret")

    def test_cpu_dockerfile_includes_ca_certificates_and_dynamic_port_healthcheck(self):
        cpu_dockerfile = (SERVER_ROOT / "Dockerfile.cpu").read_text(encoding="utf-8")
        self.assertIn("ca-certificates", cpu_dockerfile)
        self.assertIn('os.environ.get(\\"PORT\\"', cpu_dockerfile)

    def test_direct_qdrant_key_does_not_call_secrets_manager(self):
        with patch.dict(
            os.environ,
            {
                "QDRANT_URL": "https://qdrant.example",
                "QDRANT_API_KEY": "direct-key",
                "QDRANT_API_KEY_SECRET_ARN": "not-an-arn",
            },
            clear=True,
        ), patch("src.config._secret_value") as secret_value:
            settings = Settings.from_env()

        self.assertEqual(settings.qdrant_api_key, "direct-key")
        secret_value.assert_not_called()

    def test_repo_fetcher_can_create_repositories_in_configured_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "codecompass-repos"
            fetcher = RepoFetcher(base_dir=str(cache_dir))

            def fake_clone(command, capture_output, text, **kwargs):
                if command[:2] == ["git", "-C"]:
                    self.assertEqual(
                        command[2:],
                        [str(cache_dir / "example-project"), "rev-parse", "HEAD"],
                    )
                    return SimpleNamespace(
                        returncode=0,
                        stderr="",
                        stdout="0123456789abcdef\n",
                    )
                self.assertEqual(command[:3], ["git", "clone", "--depth"])
                target_dir = Path(command[-1])
                target_dir.mkdir(parents=True)
                (target_dir / "README.md").write_text("# cached\n", encoding="utf-8")
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with patch("src.repo_fetcher.subprocess.run", side_effect=fake_clone):
                repository = fetcher.clone_repository("https://github.com/example/project")

            self.assertEqual(fetcher.base_dir, cache_dir)
            self.assertTrue((cache_dir / "example-project" / "README.md").exists())
            self.assertEqual(repository["local_path"], str(cache_dir / "example-project"))
            self.assertEqual(repository["source_revision"], "0123456789abcdef")

    def test_repo_filtering_profile_counts_included_and_skipped_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "package-lock.json").write_text("{}\n", encoding="utf-8")
            (root / "image.png").write_bytes(b"not-an-image")
            profile = {}

            files = list(RepoFetcher(base_dir=directory).iter_source_files(root, profile))

        self.assertEqual([path.name for path in files], ["main.py"])
        self.assertEqual(profile["files_scanned"], 3)
        self.assertEqual(profile["files_included"], 1)
        self.assertEqual(profile["files_skipped"], 2)
        self.assertEqual(profile["skipped_ignored_filename"], 1)
        self.assertEqual(profile["skipped_unsupported_type"], 1)

    def test_cpu_dockerfile_packages_all_runtime_src_modules(self):
        import ast

        cpu_dockerfile = (SERVER_ROOT / "Dockerfile.cpu").read_text(encoding="utf-8")
        gpu_only_modules = {"embeddings"}
        seen = set()
        pending = [SERVER_ROOT / "server_app.py"]
        required_src_files = {"__init__.py"}

        while pending:
            path = pending.pop()
            if path in seen or not path.exists():
                continue
            seen.add(path)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mod_name = None
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "src":
                        for alias in node.names:
                            mod_name = alias.name
                            candidate = SERVER_ROOT / "src" / f"{mod_name}.py"
                            if (
                                mod_name not in gpu_only_modules
                                and candidate.exists()
                            ):
                                required_src_files.add(f"{mod_name}.py")
                                pending.append(candidate)
                        continue
                    if node.module.startswith("src."):
                        mod_name = node.module.split(".")[1]
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("src."):
                            mod_name = alias.name.split(".")[1]
                if mod_name and mod_name not in gpu_only_modules:
                    required_src_files.add(f"{mod_name}.py")
                    pending.append(SERVER_ROOT / "src" / f"{mod_name}.py")

        for filename in sorted(required_src_files):
            self.assertIn(
                f"src/{filename}",
                cpu_dockerfile,
                f"Missing CPU runtime module in server/Dockerfile.cpu: src/{filename}",
            )
        self.assertNotIn("src/embeddings.py", cpu_dockerfile)


if __name__ == "__main__":
    unittest.main()
