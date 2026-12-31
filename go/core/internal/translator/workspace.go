// Copyright 2026 The kagent Authors
// SPDX-License-Identifier: Apache-2.0

package translator

import (
	"fmt"
	"net/url"

	"istio.io/istio/pkg/kube/krt"
	corev1 "k8s.io/api/core/v1"

	configv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/config/v1"
	"github.com/kagent-dev/kagent/go/api/v1alpha3"
	"github.com/kagent-dev/kagent/go/core/internal/egress"
	"github.com/kagent-dev/kagent/go/pkg/workspace"
)

// CompileWorkspace resolves the selected sources and their preparation-only access.
// Secret values never enter the compiled inputs.
func CompileWorkspace(ctx krt.HandlerContext, secrets krt.Collection[*corev1.Secret], namespace string, selected *v1alpha3.WorkspaceSpec) (*configv1.GitWorkspaceConfig, egress.Access, error) {
	if selected == nil || len(selected.Repositories) == 0 {
		return nil, egress.Access{}, nil
	}
	if len(selected.Repositories) > workspace.MaxRepositories {
		return nil, egress.Access{}, NewValidationError("workspace.repositories supports at most %d repositories", workspace.MaxRepositories)
	}
	first := selected.Repositories[0]
	if first.Path != "" && first.Path != "workspace" {
		return nil, egress.Access{}, NewValidationError("invalid workspace: the first repository is checked out at /data/workspace and its path must be omitted or \"workspace\"")
	}
	config := &configv1.GitWorkspaceConfig{
		Url:           first.URL,
		Ref:           first.Ref,
		Authorization: first.CredentialRef != nil || first.CredentialProvider != nil,
	}
	for _, source := range selected.Repositories[1:] {
		config.AdditionalRepositories = append(config.AdditionalRepositories, &configv1.GitWorkspaceRepository{
			Url:           source.URL,
			Ref:           source.Ref,
			Path:          source.Path,
			Authorization: source.CredentialRef != nil || source.CredentialProvider != nil,
		})
	}
	if err := workspace.Validate(config); err != nil {
		return nil, egress.Access{}, NewValidationError("invalid workspace: %v", err)
	}
	origins := make([]string, 0, len(selected.Repositories))
	var credentials []egress.Credential
	for _, source := range selected.Repositories {
		if source.CredentialRef != nil && source.CredentialProvider != nil {
			return nil, egress.Access{}, NewValidationError("workspace allows at most one of credentialRef and credentialProvider")
		}
		u, err := url.Parse(source.URL) // validated above
		if err != nil {
			return nil, egress.Access{}, NewValidationError("invalid workspace: %v", err)
		}
		origin := egress.Origin(u)
		origins = append(origins, origin)
		if ref := source.CredentialRef; ref != nil {
			if ref.Name == "" || ref.Key == "" || (ref.Optional != nil && *ref.Optional) {
				return nil, egress.Access{}, NewValidationError("workspace credentialRef requires a Secret name and key and cannot be optional")
			}
			secret := krt.FetchOne(ctx, secrets, krt.FilterKey(namespace+"/"+ref.Name))
			if secret == nil || len((*secret).Data[ref.Key]) == 0 {
				return nil, egress.Access{}, fmt.Errorf("workspace credential Secret %s/%s key %q is missing or empty", namespace, ref.Name, ref.Key)
			}
			credentials = append(credentials, egress.Credential{Origin: origin, Header: "authorization", URI: secretURI(namespace, ref.Name, ref.Key)})
		}
		if provider := source.CredentialProvider; provider != nil {
			uri, err := egress.ProviderCredentialURI(provider.Name, namespace, provider.Path)
			if err != nil {
				return nil, egress.Access{}, NewValidationError("invalid workspace credentialProvider: %v", err)
			}
			credentials = append(credentials, egress.Credential{Origin: origin, Header: "authorization", URI: uri})
		}
	}
	access, err := egress.CanonicalAccess(origins, credentials, nil)
	if err != nil {
		return nil, egress.Access{}, NewValidationError("invalid workspace access: %v", err)
	}
	return config, access, nil
}
